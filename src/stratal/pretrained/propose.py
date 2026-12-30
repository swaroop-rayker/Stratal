"""Hub metadata-only external model proposal & dynamic registry persistence (REG-1.6, ADR-0034 §2).

Reads only Hugging Face metadata JSON (``/api/models``, ``/tree``, and ``config.json`` <= 1 MiB).
Never downloads weight files before owner approval, never allows ``trust_remote_code`` /
``auto_map``, and excludes pickle/unverified binaries (NFR-8).
"""

from __future__ import annotations

import json
import re
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, BinaryIO, cast

from sqlalchemy import select
from sqlalchemy.orm import Session

from stratal.core.errors import DependencyUnavailable, ValidationFailed
from stratal.db.models import ExternalModel
from stratal.mon.events import utc_now
from stratal.pretrained.catalog import (
    CATALOG,
    ModelFile,
    PretrainedModel,
    Role,
    all_models,
    external_config_summary,
    load_external_models,
    save_external_registry,
)
from stratal.pretrained.families import ModelFamily, family_for_model_type, supported_model_types
from stratal.pretrained.memory_estimate import (
    NFR1_CAP_MB,
    ConfigDims,
    MemoryEstimate,
    estimate_adapter_memory,
)
from stratal.pretrained.status import models_dir

HUB = "https://huggingface.co"
MAX_CONFIG_BYTES = 1 * 1024 * 1024  # 1 MiB hard cap for remote config.json
Opener = Callable[[str], BinaryIO]

PICKLE_OR_UNSAFE_SUFFIXES: frozenset[str] = frozenset(
    {".bin", ".pt", ".pth", ".ckpt", ".pkl", ".pickle", ".h5", ".msgpack", ".ot", ".onnx", ".py"}
)
ALLOWED_EXACT_NAMES: frozenset[str] = frozenset(
    {
        "config.json",
        "generation_config.json",
        "preprocessor_config.json",
        "processor_config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "added_tokens.json",
        "vocab.json",
        "vocab.txt",
        "merges.txt",
        "sentencepiece.bpe.model",
        "spiece.model",
        "source.spm",
        "target.spm",
        "model.safetensors.index.json",
        "model_index.json",
        "README.md",
        "LICENSE",
        "LICENSE.md",
        "LICENSE.txt",
    }
)
ALLOWED_SUFFIXES: tuple[str, ...] = (".safetensors", ".gguf", ".spm")
SLUG_RE = re.compile(r"^[a-z0-9][a-z0-9._-]{1,79}$")


def _open_url(url: str) -> BinaryIO:
    request = urllib.request.Request(url, headers={"User-Agent": "stratal-model-propose"})
    return urllib.request.urlopen(request, timeout=30)


def _read_bounded(opener: Opener, url: str, limit: int) -> bytes:
    try:
        with opener(url) as response:
            data = response.read(limit + 1)
    except urllib.error.HTTPError as exc:
        raise DependencyUnavailable(
            f"Hugging Face returned HTTP {exc.code} for {url}.",
            suggested_action="Check the repository ID and revision, or import the model locally.",
        ) from None
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise DependencyUnavailable(
            f"Could not contact Hugging Face ({exc}).",
            suggested_action="Check network connectivity, or use Local folder / Browse PC import.",
        ) from None
    if len(data) > limit:
        raise ValidationFailed(
            f"Metadata file at {url} exceeds the {limit // 1024} KiB cap.",
            suggested_action="Inspect the repository manually before proposing it.",
        )
    return data


def slugify_model_name(raw: str) -> str:
    """Turn a repo ID or folder name into a safe lowercase catalog slug."""
    tail = raw.strip().split("/")[-1].lower()
    cleaned = re.sub(r"[^a-z0-9._-]+", "-", tail).strip("-._")
    if len(cleaned) < 2:
        cleaned = f"model-{cleaned or 'ext'}"
    return cleaned[:80]


def is_safe_model_file(rel_path: str) -> bool:
    """Whether ``rel_path`` is an allow-listed weight, config, tokenizer, or licence file."""
    norm = rel_path.replace("\\", "/").lstrip("/")
    if not norm or norm.startswith(".") or "/." in norm:
        return False
    name = norm.rsplit("/", 1)[-1]
    lower = name.lower()
    if any(lower.endswith(bad) for bad in PICKLE_OR_UNSAFE_SUFFIXES):
        return False
    if name in ALLOWED_EXACT_NAMES or lower.startswith("license"):
        return True
    if lower.endswith(".safetensors.index.json"):
        return True
    return lower.endswith(ALLOWED_SUFFIXES)


def is_refused_weight_or_code(rel_path: str) -> str | None:
    """Return a human-readable refusal reason for pickle/code files, else ``None``."""
    lower = rel_path.lower()
    if lower.endswith((".bin", ".pt", ".pth", ".ckpt", ".pkl", ".pickle")):
        return "pickle weights (banned by NFR-8)"
    if lower.endswith(".py"):
        return "custom Python code (trust_remote_code banned by NFR-8)"
    if lower.endswith((".h5", ".msgpack", ".ot", ".onnx")):
        return "unsupported binary format"
    return None


@dataclass(frozen=True)
class ProposalIssue:
    code: str
    detail: str
    suggested_action: str

    def view(self) -> dict[str, str]:
        return {
            "code": self.code,
            "detail": self.detail,
            "suggested_action": self.suggested_action,
        }


@dataclass(frozen=True)
class RefusedFile:
    path: str
    size: int
    reason: str

    def view(self) -> dict[str, Any]:
        return {"path": self.path, "size": self.size, "reason": self.reason}


@dataclass(frozen=True)
class ModelProposal:
    """Structured result of proposing an external model (Hub or Local PC)."""

    source_kind: str
    name: str
    display: str
    repo_id: str
    revision: str
    licence: str
    gated: bool
    model_type: str
    family: str
    role: str
    purpose: str
    approved_for_catalog: bool
    included_files: tuple[ModelFile, ...]
    refused_files: tuple[RefusedFile, ...]
    issues: tuple[ProposalIssue, ...]
    vram_estimate: MemoryEstimate | None
    config_summary: dict[str, Any] = field(default_factory=lambda: dict[str, Any]())
    catalog_snippet: str = ""
    pull_command: str = ""

    @property
    def total_bytes(self) -> int:
        return sum(f.size for f in self.included_files)

    @property
    def weights_bytes(self) -> int:
        return sum(
            f.size for f in self.included_files if f.path.endswith((".safetensors", ".gguf"))
        )

    def to_pretrained_model(self) -> PretrainedModel:
        if not self.approved_for_catalog:
            first = self.issues[0].detail if self.issues else "Proposal was refused."
            raise ValidationFailed(
                first,
                suggested_action=self.issues[0].suggested_action if self.issues else None,
            )
        return PretrainedModel(
            name=self.name,
            repo_id=self.repo_id,
            revision=self.revision,
            role=cast(Role, self.role),
            display=self.display,
            licence=self.licence,
            purpose=self.purpose,
            files=self.included_files,
            source_kind=self.source_kind,
            family=self.family,
        )

    def view(self) -> dict[str, Any]:
        return {
            "source_kind": self.source_kind,
            "name": self.name,
            "display": self.display,
            "repo_id": self.repo_id,
            "revision": self.revision,
            "licence": self.licence,
            "gated": self.gated,
            "model_type": self.model_type,
            "family": self.family,
            "role": self.role,
            "purpose": self.purpose,
            "approved_for_catalog": self.approved_for_catalog,
            "total_bytes": self.total_bytes,
            "weights_bytes": self.weights_bytes,
            "included_files": [
                {"path": f.path, "size": f.size, "sha256": f.sha256, "git_oid": f.git_oid}
                for f in self.included_files
            ],
            "refused_files": [rf.view() for rf in self.refused_files],
            "issues": [issue.view() for issue in self.issues],
            "vram_estimate": None
            if self.vram_estimate is None
            else {
                "trainable_parameters": self.vram_estimate.trainable_parameters,
                "adapter_mb": self.vram_estimate.adapter_mb,
                "base_mb": self.vram_estimate.base_mb,
                "activations_mb": self.vram_estimate.activations_mb,
                "vram_mb": self.vram_estimate.vram_mb,
                "cap_mb": self.vram_estimate.cap_mb,
                "fits_nfr1": self.vram_estimate.fits_nfr1,
                "suggestions": list(self.vram_estimate.suggestions),
            },
            "config_summary": self.config_summary,
            "catalog_snippet": self.catalog_snippet,
            "pull_command": self.pull_command,
        }


def render_catalog_snippet(
    *,
    name: str,
    repo_id: str,
    revision: str,
    role: str,
    display: str,
    licence: str,
    purpose: str,
    files: Sequence[ModelFile],
) -> str:
    """Format a copyable ``PretrainedModel(...)`` block for ``catalog.py``."""
    lines = [
        "PretrainedModel(",
        f"    name={name!r},",
        f"    repo_id={repo_id!r},",
        f"    revision={revision!r},",
        f"    role={role!r},",
        f"    display={display!r},",
        f"    licence={licence!r},",
        f"    purpose={purpose!r},",
        "    files=(",
    ]
    for f in files:
        if f.sha256 is not None:
            lines.append(f"        ModelFile({f.path!r}, {f.size}, sha256={f.sha256!r}),")
        elif f.git_oid is not None:
            lines.append(f"        ModelFile({f.path!r}, {f.size}, git_oid={f.git_oid!r}),")
        else:
            lines.append(f"        ModelFile({f.path!r}, {f.size}),")
    lines.append("    ),")
    lines.append("),")
    return "\n".join(lines)


def evaluate_model_candidate(
    *,
    source_kind: str,
    repo_id: str,
    revision: str,
    files: Sequence[ModelFile],
    refused_files: Sequence[RefusedFile],
    config_json: Mapping[str, Any] | None,
    licence: str,
    gated: bool = False,
    name: str | None = None,
    display: str | None = None,
    role_override: str | None = None,
    extra_issues: Sequence[ProposalIssue] = (),
    gguf_meta: Mapping[str, Any] | None = None,
    extra_summary: Mapping[str, Any] | None = None,
) -> ModelProposal:
    """Shared security, architecture, and NFR-1 VRAM evaluator for Hub and Local PC imports."""
    issues: list[ProposalIssue] = list(extra_issues)
    slug = slugify_model_name(name or repo_id)
    if not SLUG_RE.match(slug):
        issues.append(
            ProposalIssue(
                "invalid_name",
                f"Model slug {slug!r} must be 2–80 lowercase alphanumeric/dash/dot/underscore "
                "characters.",
                "Choose a simpler model name.",
            )
        )

    if gated:
        issues.append(
            ProposalIssue(
                "gated_repo",
                f"{repo_id} is gated and requires a Hugging Face account/token.",
                "Choose an ungated model or download it locally with your own account and use "
                "Local PC import.",
            )
        )

    safetensors_files = [f for f in files if f.path.lower().endswith(".safetensors")]
    gguf_files = [f for f in files if f.path.lower().endswith(".gguf")]
    has_weights = bool(safetensors_files or gguf_files)
    if not has_weights:
        refused_names = ", ".join(rf.path for rf in refused_files[:5]) or "none found"
        issues.append(
            ProposalIssue(
                "no_safetensors",
                f"No .safetensors or .gguf weight files found (refused files: {refused_names}).",
                "Use a repository or local folder with safetensors/GGUF weights, or pin an "
                "SFconvertbot safetensors PR revision (ADR-0009 Addendum A).",
            )
        )

    if config_json is not None and config_json.get("auto_map"):
        issues.append(
            ProposalIssue(
                "remote_code_required",
                "config.json contains 'auto_map', which requires trust_remote_code "
                "(banned by NFR-8).",
                "Choose a model implemented natively in transformers without custom "
                "repository code.",
            )
        )

    # Resolve model_type and family (safetensors config.json or GGUF LLM)
    is_gguf_only = bool(gguf_files) and not safetensors_files
    model_type = (
        "gguf" if is_gguf_only else str((config_json or {}).get("model_type") or "").strip().lower()
    )
    family_obj: ModelFamily | None = family_for_model_type(model_type)
    already_explained_missing = any(
        i.code
        in {
            "missing_config",
            "invalid_config",
            "diffusers_pipeline_not_supported",
            "gated_repo",
        }
        for i in issues
    )
    if family_obj is None and not (not model_type and already_explained_missing):
        issues.append(
            ProposalIssue(
                "unsupported_architecture",
                f"Architecture model_type={model_type or 'missing'!r} is inspectable here, "
                f"but cannot be downloaded or trained — Stratal supports "
                f"{', '.join(supported_model_types())}.",
                "Choose a supported decoder LLM, seq2seq, text encoder, vision encoder, "
                "or GGUF LLM to download and fine-tune.",
            )
        )

    role = role_override or (family_obj.role if family_obj is not None else "")
    if family_obj is not None and role_override is not None and role_override != family_obj.role:
        # Allow translator <-> seq2seq_base equivalence only.
        seq_roles = {"translator", "seq2seq_base"}
        if not ({role_override, family_obj.role} <= seq_roles):
            issues.append(
                ProposalIssue(
                    "role_mismatch",
                    f"Role {role_override!r} does not match architecture {family_obj.model_type!r} "
                    f"(expected {family_obj.role!r}).",
                    f"Use role {family_obj.role!r} or omit the role override.",
                )
            )

    # Estimate NFR-1 VRAM at smallest sensible training setting (or GGUF serving size)
    weights_bytes = sum(f.size for f in files if f.path.endswith((".safetensors", ".gguf")))
    estimate: MemoryEstimate | None = None
    if family_obj is not None and has_weights:
        if is_gguf_only:
            # GGUF LLM served through Ollama: check file size + KV cache against 5.1 GB card cap.
            gguf_mb = round(weights_bytes / float(2**20), 1)
            est_mb = round(gguf_mb + 600.0, 1)  # 4096 ctx KV + CUDA overhead
            fits = est_mb <= NFR1_CAP_MB
            estimate = MemoryEstimate(
                trainable_parameters=0,
                adapter_mb=0.0,
                base_mb=gguf_mb,
                activations_mb=600.0,
                vram_mb=est_mb,
                cap_mb=NFR1_CAP_MB,
                fits_nfr1=fits,
                suggestions=()
                if fits
                else ("Choose a smaller quantization (e.g. Q4_K_M) or a <= 4B parameter GGUF.",),
            )
            if not fits:
                issues.append(
                    ProposalIssue(
                        "exceeds_vram_budget",
                        f"GGUF model needs ~{est_mb / 1024:.2f} GB VRAM (over 5.1 GB NFR-1 cap).",
                        estimate.suggestions[0],
                    )
                )
        elif config_json is not None:
            dims = ConfigDims.from_config_json(config_json, weights_bytes=weights_bytes)
            # Check smallest sensible setting so valid bases aren't rejected just for large batch
            min_est = estimate_adapter_memory(
                dims,
                role=role,
                method=family_obj.default_method,
                rank=8,
                target_modules=family_obj.default_targets,
                batch_size=1,
                max_tokens=min(128, family_obj.default_max_tokens),
                token_budget=256 if family_obj.default_method == "qlora" else None,
                precision="bf16",
                grad_checkpointing=True,
                cap_mb=NFR1_CAP_MB,
            )
            # Report default-setting estimate when min setting fits; otherwise report min_est
            default_est = estimate_adapter_memory(
                dims,
                role=role,
                method=family_obj.default_method,
                rank=8,
                target_modules=family_obj.default_targets,
                batch_size=family_obj.default_batch_size,
                max_tokens=family_obj.default_max_tokens,
                token_budget=512 if family_obj.default_method == "qlora" else None,
                precision=family_obj.default_precision
                if family_obj.default_precision != "4bit"
                else "bf16",
                grad_checkpointing=(family_obj.default_method == "qlora"),
                cap_mb=NFR1_CAP_MB,
            )
            estimate = default_est if default_est.fits_nfr1 else min_est
            if not min_est.fits_nfr1:
                issues.append(
                    ProposalIssue(
                        "exceeds_vram_budget",
                        f"Minimum VRAM estimate is {min_est.vram_mb / 1024:.2f} GB, above the "
                        f"{NFR1_CAP_MB / 1024:.1f} GB NFR-1 cap.",
                        "; ".join(min_est.suggestions) or "Choose a smaller model.",
                    )
                )

    display_name = display or (
        f"{repo_id.split('/')[-1]} ({family_obj.display})"
        if family_obj is not None
        else repo_id.split("/")[-1]
    )
    purpose = (
        f"External {role} ({family_obj.display}): auto-configured for "
        f"{', '.join(family_obj.tasks)} (REG-1.6, ADR-0034)"
        if family_obj is not None
        else "External model (refused)"
    )

    config_summary: dict[str, Any] = {
        "model_type": model_type,
        "architectures": list((config_json or {}).get("architectures") or []),
        "default_targets": list(family_obj.default_targets) if family_obj else [],
        "modules_to_save": list(family_obj.modules_to_save) if family_obj else [],
        "tasks": list(family_obj.tasks) if family_obj else [],
        "default_method": family_obj.default_method if family_obj else "",
        "default_precision": family_obj.default_precision if family_obj else "",
    }
    if config_json:
        for k in (
            "hidden_size",
            "dim",
            "d_model",
            "num_hidden_layers",
            "n_layers",
            "vocab_size",
            "image_size",
            "patch_size",
            "id2label",
            "num_labels",
        ):
            if k in config_json:
                config_summary[k] = config_json[k]
    if gguf_meta:
        config_summary["gguf"] = dict(gguf_meta)
    if extra_summary:
        config_summary.update(extra_summary)

    approved = len(issues) == 0
    snippet = (
        render_catalog_snippet(
            name=slug,
            repo_id=repo_id,
            revision=revision,
            role=role,
            display=display_name,
            licence=licence,
            purpose=purpose,
            files=files,
        )
        if approved
        else ""
    )
    return ModelProposal(
        source_kind=source_kind,
        name=slug,
        display=display_name,
        repo_id=repo_id,
        revision=revision,
        licence=licence,
        gated=gated,
        model_type=model_type,
        family=family_obj.model_type if family_obj else "",
        role=role,
        purpose=purpose,
        approved_for_catalog=approved,
        included_files=tuple(files),
        refused_files=tuple(refused_files),
        issues=tuple(issues),
        vram_estimate=estimate,
        config_summary=config_summary,
        catalog_snippet=snippet,
        pull_command=f"docker compose run --rm dev python -m stratal.cli models pull {slug}",
    )


def _extract_hf_licence(info: Mapping[str, Any]) -> str:
    card = info.get("cardData")
    if isinstance(card, Mapping):
        lic = cast(Mapping[str, Any], card).get("license")
        if isinstance(lic, str) and lic.strip():
            return lic.strip()
        if isinstance(lic, list) and lic:
            return ", ".join(str(x) for x in cast(list[Any], lic))
    tags = info.get("tags")
    if isinstance(tags, list):
        for tag in cast(list[Any], tags):
            if isinstance(tag, str) and tag.startswith("license:"):
                return tag.split(":", 1)[1].strip()
    return "unknown"


extract_hf_licence = _extract_hf_licence
open_url = _open_url
read_bounded = _read_bounded


def propose_hf_model(
    repo_id: str,
    *,
    revision: str | None = None,
    role: str | None = None,
    name: str | None = None,
    opener: Opener = _open_url,
) -> ModelProposal:
    """Inspect a Hugging Face repo via metadata APIs only — never downloads weights (REG-1.6)."""
    cleaned_repo = repo_id.strip().strip("/")
    if "/" not in cleaned_repo or ".." in cleaned_repo:
        raise ValidationFailed(
            f"Repository ID {repo_id!r} must have the form 'owner/model-name'.",
            suggested_action="Pass a full Hugging Face repository ID like "
            "'distilbert/distilbert-base-uncased'.",
        )
    encoded_repo = urllib.parse.quote(cleaned_repo, safe="/")
    info_url = (
        f"{HUB}/api/models/{encoded_repo}/revision/{urllib.parse.quote(revision.strip(), safe='')}"
        if revision
        else f"{HUB}/api/models/{encoded_repo}"
    )
    info_raw = _read_bounded(opener, info_url, MAX_CONFIG_BYTES)
    info: dict[str, Any] = dict(json.loads(info_raw.decode("utf-8")))
    sha = str(info.get("sha") or revision or "main")
    gated = bool(info.get("gated"))
    licence = _extract_hf_licence(info)

    tree_url = (
        f"{HUB}/api/models/{encoded_repo}/tree/{urllib.parse.quote(sha, safe='')}?recursive=1"
    )
    tree_raw = _read_bounded(opener, tree_url, 4 * 1024 * 1024)
    tree_entries: list[dict[str, Any]] = [
        dict(cast(dict[str, Any], e))
        for e in cast(list[Any], json.loads(tree_raw.decode("utf-8")))
        if isinstance(e, dict)
    ]

    included: list[ModelFile] = []
    refused: list[RefusedFile] = []
    has_config = False
    has_model_index = False
    for entry in sorted(tree_entries, key=lambda e: str(e.get("path", ""))):
        if entry.get("type") != "file":
            continue
        path = str(entry.get("path") or "")
        lfs = entry.get("lfs")
        if isinstance(lfs, Mapping):
            lfs_map = cast(Mapping[str, Any], lfs)
            size = int(lfs_map.get("size") or entry.get("size") or 0)
            sha256 = str(lfs_map.get("oid") or "") or None
            git_oid = None
        else:
            size = int(entry.get("size") or 0)
            sha256 = None
            git_oid = str(entry.get("oid") or "") or None
        reason = is_refused_weight_or_code(path)
        if reason is not None:
            refused.append(RefusedFile(path, size, reason))
            continue
        if is_safe_model_file(path):
            included.append(ModelFile(path=path, size=size, sha256=sha256, git_oid=git_oid))
            if path == "config.json":
                has_config = True
            elif path == "model_index.json":
                has_model_index = True

    config_json: dict[str, Any] | None = None
    extra_issues: list[ProposalIssue] = []
    extra_summary: dict[str, Any] = {}
    if isinstance(info.get("pipeline_tag"), str) and info["pipeline_tag"]:
        extra_summary["pipeline_tag"] = str(info["pipeline_tag"])
    if isinstance(info.get("library_name"), str) and info["library_name"]:
        extra_summary["library_name"] = str(info["library_name"])

    if has_config and not gated:
        cfg_url = f"{HUB}/{encoded_repo}/resolve/{urllib.parse.quote(sha, safe='')}/config.json"
        cfg_raw = _read_bounded(opener, cfg_url, MAX_CONFIG_BYTES)
        try:
            config_json = dict(json.loads(cfg_raw.decode("utf-8")))
        except ValueError:
            extra_issues.append(
                ProposalIssue(
                    "invalid_config",
                    "config.json is not valid JSON.",
                    "Inspect the repository on Hugging Face.",
                )
            )
    elif has_model_index and not gated:
        idx_url = (
            f"{HUB}/{encoded_repo}/resolve/{urllib.parse.quote(sha, safe='')}/model_index.json"
        )
        idx_raw = _read_bounded(opener, idx_url, MAX_CONFIG_BYTES)
        pipeline_class = "DiffusersPipeline"
        components: list[str] = []
        try:
            idx_json = dict(json.loads(idx_raw.decode("utf-8")))
            if isinstance(idx_json.get("_class_name"), str) and idx_json["_class_name"]:
                pipeline_class = str(idx_json["_class_name"])
            components = sorted(
                k for k, v in idx_json.items() if not k.startswith("_") and v is not None
            )
        except ValueError:
            pass
        extra_summary["pipeline_class"] = pipeline_class
        if components:
            extra_summary["components"] = components
        weight_gb = sum(
            f.size for f in included if f.path.lower().endswith((".safetensors", ".gguf"))
        ) / float(2**30)
        size_note = f", ~{weight_gb:.1f} GB of weights" if weight_gb >= 0.05 else ""
        vram_note = (
            " Its weights also exceed this laptop's 5.1 GB NFR-1 VRAM cap (6 GB RTX 4050)."
            if weight_gb > 5.1
            else ""
        )
        comp_note = (
            f" across {len(components)} components ({', '.join(components[:5])})"
            if components
            else ""
        )
        extra_issues.append(
            ProposalIssue(
                "diffusers_pipeline_not_supported",
                f"Multi-component diffusers pipeline ({pipeline_class}{size_note}{comp_note}). "
                f"Metadata is inspectable here, but it cannot be downloaded or trained.{vram_note}",
                "Stratal supports downloading single-model transformers (decoder LLM, seq2seq, "
                "text encoder, vision encoder) and GGUF LLMs that fit the 5.1 GB VRAM cap.",
            )
        )
    elif not has_config and not any(f.path.endswith(".gguf") for f in included):
        lib = extra_summary.get("library_name")
        lib_note = f" (library: {lib})" if lib else ""
        extra_issues.append(
            ProposalIssue(
                "missing_config",
                f"Repository{lib_note} has no root config.json and no .gguf file. "
                "Metadata is inspectable here, but it cannot be downloaded or trained.",
                "Choose a standard single-model Hugging Face transformers repository "
                "or a GGUF file.",
            )
        )

    return evaluate_model_candidate(
        source_kind="huggingface",
        repo_id=cleaned_repo,
        revision=sha,
        files=included,
        refused_files=refused,
        config_json=config_json,
        licence=licence,
        gated=gated,
        name=name,
        role_override=role,
        extra_issues=extra_issues,
        extra_summary=extra_summary,
    )


def register_external_model(
    session: Session,
    data_dir: Path,
    proposal: ModelProposal,
) -> PretrainedModel:
    """Persist an approved external model in PostgreSQL and mirror to ``external-registry.json``.

    Makes the model immediately available across ``api``, ``worker-gpu``, and ``inference``
    without editing Python code or rebuilding Docker images (ADR-0034 §2).
    """
    model = proposal.to_pretrained_model()
    if model.name in CATALOG:
        raise ValidationFailed(
            f"{model.name!r} is already a built-in catalog model.",
            suggested_action="Choose a distinct name for your external model.",
        )
    now = utc_now()
    files_json = [
        {"path": f.path, "size": f.size, "sha256": f.sha256, "git_oid": f.git_oid}
        for f in model.files
    ]
    existing = session.get(ExternalModel, model.name)
    if existing is None:
        session.add(
            ExternalModel(
                name=model.name,
                display=model.display,
                role=model.role,
                family=model.family,
                source_kind=model.source_kind,
                repo_id=model.repo_id,
                revision=model.revision,
                licence=model.licence,
                purpose=model.purpose,
                files=files_json,
                config_summary=dict(proposal.config_summary),
                created_at=now,
                approved_at=now,
            )
        )
    else:
        existing.display = model.display
        existing.role = model.role
        existing.family = model.family
        existing.source_kind = model.source_kind
        existing.repo_id = model.repo_id
        existing.revision = model.revision
        existing.licence = model.licence
        existing.purpose = model.purpose
        existing.files = files_json
        existing.config_summary = dict(proposal.config_summary)
        existing.approved_at = now
    session.flush()
    sync_external_registry(session, data_dir)
    return model


def sync_external_registry(session: Session, data_dir: Path) -> None:
    """Write ``/data/models/external-registry.json`` from the ``external_models`` table."""
    rows = session.scalars(select(ExternalModel).order_by(ExternalModel.name)).all()
    entries: list[tuple[PretrainedModel, Mapping[str, Any]]] = []
    for row in rows:
        files = tuple(
            ModelFile(
                path=str(f["path"]),
                size=int(f["size"]),
                sha256=str(f["sha256"]) if f.get("sha256") is not None else None,
                git_oid=str(f["git_oid"]) if f.get("git_oid") is not None else None,
            )
            for f in (row.files or [])
        )
        m = PretrainedModel(
            name=row.name,
            repo_id=row.repo_id,
            revision=row.revision,
            role=cast(Role, row.role),
            display=row.display,
            licence=row.licence,
            purpose=row.purpose,
            files=files,
            source_kind=row.source_kind,
            family=row.family,
        )
        entries.append((m, dict(row.config_summary or {})))
    save_external_registry(models_dir(data_dir), entries)


def ensure_external_synced(data_dir: Path, name: str) -> PretrainedModel:
    """Return a built-in or external model registered under ``data_dir/models``."""
    available = all_models(models_dir(data_dir))
    if name in available:
        return available[name]
    ext = load_external_models(models_dir(data_dir))
    if name in ext:
        return ext[name]
    raise ValidationFailed(
        f"{name!r} is not registered.",
        suggested_action="Propose or import it first via SCR-11 Add external model.",
    )


def get_external_summary(data_dir: Path, name: str) -> dict[str, Any]:
    return external_config_summary(models_dir(data_dir), name)
