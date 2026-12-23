# pyright: basic, reportMissingImports=false
# PyTorch, PEFT and safetensors are installed only in the worker images.
"""A LoRA run's checkpoint (ADR-0026 rule 18): the LoRA, the 8-bit optimizer, the scaler,
the position and the validation history. Nothing is pickled (NFR-8).

**Self-contained (ADR-0027 rule 4):** a bundle's ``run.py`` resumes after a Colab disconnect
with the same code. Every random choice of a step comes from (seed, step) (rule 13), so the
position is all a resume needs to replay the steps it missed.

Files ``ckpt-<step>.safetensors`` (tensors) and ``ckpt-<step>.json`` (the rest), written
through temporary names; the last two checkpoints are kept.
"""

import json
import os
from collections.abc import Callable
from pathlib import Path
from typing import Any

FORMAT = 1
KEEP = 2


def _write(path: Path, write: Callable[[Path], object]) -> None:
    partial = path.with_name(path.name + ".part")
    write(partial)
    with partial.open("rb") as handle:
        os.fsync(handle.fileno())
    os.replace(partial, path)


def _flatten(optimizer: Any) -> tuple[dict[str, Any], dict[str, Any]]:
    """The optimizer's state as tensors and JSON; bitsandbytes nests its quantised state one
    dict deeper, so keys are paths joined by "/" (S-12)."""
    state = optimizer.state_dict()
    tensors: dict[str, Any] = {}
    scalars: dict[str, Any] = {}

    def walk(prefix: str, value: Any) -> None:
        if hasattr(value, "detach"):
            tensors[f"optim/{prefix}"] = value.detach().contiguous().cpu()
        elif isinstance(value, dict):
            for key, inner in value.items():
                walk(f"{prefix}/{key}", inner)
        else:
            scalars[prefix] = value

    for index, values in state["state"].items():
        walk(str(index), values)
    return tensors, {"param_groups": state["param_groups"], "scalars": scalars}


def _unflatten(tensors: dict[str, Any], meta: dict[str, Any]) -> dict[str, Any]:
    state: dict[int, dict[str, Any]] = {}
    items = [(k.removeprefix("optim/"), v) for k, v in tensors.items() if k.startswith("optim/")]
    for path, value in [*items, *meta["scalars"].items()]:
        index, *keys = path.split("/")
        node = state.setdefault(int(index), {})
        for key in keys[:-1]:
            node = node.setdefault(key, {})
        node[keys[-1]] = value
    return {"state": state, "param_groups": meta["param_groups"]}


def save(
    folder: Path,
    opened: Any,
    *,
    step: int,
    update: int,
    history: list[dict[str, Any]],
    extra: dict[str, Any],
    weights_of: Callable[[Any], dict[str, Any]] | None = None,
) -> Path:
    """Write a checkpoint at ``step`` (an accumulation boundary); returns its JSON's path.
    ``weights_of`` gives the tensors to keep instead of the LoRA's (EVAL-1.4: a scratch
    model's whole state)."""
    from safetensors.torch import save_file

    if weights_of is None:
        from peft.utils import get_peft_model_state_dict

        state = get_peft_model_state_dict(opened.unet)
    else:
        state = weights_of(opened.unet)
    folder.mkdir(parents=True, exist_ok=True)
    tensors = {f"adapter/{k}": v.detach().cpu().contiguous() for k, v in state.items()}
    optim_tensors, optim_meta = _flatten(opened.optimizer)
    tensors.update(optim_tensors)
    meta = {
        "format": FORMAT,
        "kind": "lora",
        "step": step,
        "update": update,
        "history": history,
        "optimizer": optim_meta,
        "scaler": opened.scaler.state_dict(),
        **extra,
    }
    stem = f"ckpt-{step:09d}"
    _write(folder / f"{stem}.safetensors", lambda p: save_file(tensors, str(p)))
    _write(folder / f"{stem}.json", lambda p: p.write_text(json.dumps(meta), encoding="utf-8"))
    kept = sorted(folder.glob("ckpt-*.json"))[-KEEP:]
    for old in folder.glob("ckpt-*"):
        if old.with_suffix(".json") not in kept:
            old.unlink(missing_ok=True)
    return folder / f"{stem}.json"


def latest(folder: Path) -> Path | None:
    found = sorted(folder.glob("ckpt-*.json")) if folder.is_dir() else []
    return found[-1] if found else None


def restore(
    meta_path: Path, opened: Any, load_weights: Callable[[Any, dict[str, Any]], None] | None = None
) -> dict[str, Any]:
    """Load a checkpoint into an opened state; returns its JSON (step, update, history…).
    A LoRA weight that does not fit refuses the checkpoint. ``load_weights`` loads the
    tensors instead of PEFT (EVAL-1.4; it must refuse what does not fit)."""
    from safetensors.torch import load_file

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    tensors = load_file(str(meta_path.with_suffix(".safetensors")))
    adapter = {
        k.removeprefix("adapter/"): v for k, v in tensors.items() if k.startswith("adapter/")
    }
    if load_weights is not None:
        load_weights(opened.unet, adapter)
    else:
        from peft.utils import set_peft_model_state_dict

        result = set_peft_model_state_dict(opened.unet, adapter)
        if getattr(result, "unexpected_keys", None):
            raise ValueError(f"The checkpoint {meta_path.name} does not fit this LoRA.")
    opened.optimizer.load_state_dict(_unflatten(tensors, meta["optimizer"]))
    opened.scaler.load_state_dict(meta["scaler"])
    return meta
