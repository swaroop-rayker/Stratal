# pyright: basic, reportMissingImports=false
# Unified format-2 bundle entry point; runs on Kaggle or Colab beside stratal_remote/.
"""Run a Stratal format-2 remote bundle (train, eval, or batch infer; RUN-1.14, RUN-1.15, EVAL-1.6).

    pip install -r requirements.txt
    python run.py                                         # inline data/weights
    python run.py --data-pack pk_xxx.zip                  # verified Data Pack
    python run.py --weights-pack pk_yyy.zip --resume      # verified Weights Pack + resume

Verifies bundle file hashes, verifies any referenced Data/Weights Packs via byte-identical
``stratal_remote/packs.py``, checks Colab's ``torchao`` compatibility (E-038), downloads Hub
bases at pinned revisions with per-file SHA-256 verification, and executes byte-identical
local Stratal runner code from ``stratal_remote/remote_runner.py``.
"""

import argparse
import hashlib
import json
import sys
import zipfile
from pathlib import Path
from typing import NoReturn

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
MIN_TORCH = (2, 5)
MIN_TORCHAO = (0, 16)


def say(message: str) -> None:
    print(message, flush=True)


def fail(message: str) -> NoReturn:
    say(f"STOPPED: {message}")
    sys.exit(2)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def git_oid(path: Path) -> str:
    data = path.read_bytes()
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def check_bundle(manifest: dict) -> None:
    for item in manifest["files"]:
        path = HERE / item["path"]
        if (
            not path.is_file()
            or path.stat().st_size != item["bytes"]
            or sha256(path) != item["sha256"]
        ):
            fail(f"{item['path']} is missing or changed; unzip the bundle again.")
    say(
        f"Bundle {manifest['bundle_id']} ({manifest['kind']}/{manifest['family']}): "
        f"{len(manifest['files'])} files checked."
    )


def _leading_version(text: str) -> tuple[int, ...]:
    parts: list[int] = []
    for piece in text.split("+")[0].split("."):
        digits = "".join(c for c in piece if c.isdigit()) if piece[:1].isdigit() else ""
        if not digits:
            break
        parts.append(int(digits))
    return tuple(parts)


def check_packages() -> None:
    from importlib import metadata

    try:
        found = metadata.version("torchao")
    except metadata.PackageNotFoundError:
        return
    if _leading_version(found) < MIN_TORCHAO:
        fail(
            f"torchao {found} is installed and too old for PEFT (needs >= 0.16). "
            "Run `pip uninstall -y torchao`, then run.py again."
        )


def check_torch() -> None:
    import torch

    ver = tuple(int(x) for x in torch.__version__.split("+")[0].split(".")[:2])
    if ver < MIN_TORCH:
        fail(f"PyTorch {torch.__version__} is too old; Stratal requires >= 2.5.")


def resolve_pack(
    pack_arg: Path | None, expected: dict | None, work_dir: Path, label: str
) -> Path | None:
    if expected is None:
        return None
    if pack_arg is None:
        fail(f"This bundle requires {label} pack {expected['pack_id']} (pass --{label}-pack PATH).")
    from stratal_remote.packs import PackProblem, verify_pack

    try:
        verify_pack(
            pack_arg,
            expected_pack_id=expected["pack_id"],
            expected_kind=expected["kind"],
            expected_manifest_sha256=expected.get("manifest_sha256"),
        )
    except PackProblem as exc:
        fail(f"{label} pack failed verification ({exc.reason}): {exc.detail}")
    if pack_arg.is_dir():
        return pack_arg
    dest = work_dir / f"pack_{expected['pack_id']}"
    if not (dest / "pack_manifest.json").is_file():
        dest.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(pack_arg) as zf:
            zf.extractall(dest)
    say(f"Verified {label} pack {expected['pack_id']}.")
    return dest


def download_hub_base(base: dict, folder: Path) -> Path:
    from huggingface_hub import hf_hub_download

    folder.mkdir(parents=True, exist_ok=True)
    for item in base["files"]:
        target = folder / item["path"]
        if not target.is_file() or target.stat().st_size != item["size"]:
            say(f"Downloading {item['path']} ({item['size'] / 2**20:.1f} MB)")
            hf_hub_download(
                base["repo_id"], item["path"], revision=base["revision"], local_dir=folder
            )
        ok = (
            sha256(target) == item["sha256"]
            if item.get("sha256")
            else git_oid(target) == item["git_oid"]
        )
        if not ok:
            fail(f"{item['path']} failed hash check against pinned revision {base['revision']}.")
    say(f"Base {base['repo_id']}@{base['revision'][:7]}: {len(base['files'])} files checked.")
    return folder


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a Stratal format-2 remote bundle.")
    parser.add_argument("--out", type=Path, default=HERE / "output")
    parser.add_argument("--work", type=Path, default=HERE / "work")
    parser.add_argument("--data-pack", type=Path, default=None)
    parser.add_argument("--weights-pack", type=Path, default=None)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--tiny", action="store_true")
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--max-steps", type=int, default=None)
    args = parser.parse_args()

    manifest = json.loads((HERE / "manifest.json").read_text(encoding="utf-8"))
    check_bundle(manifest)
    check_packages()
    check_torch()

    packs = manifest.get("packs") or {}
    data_root = resolve_pack(args.data_pack, packs.get("data"), args.work, "data") or (
        HERE / "data"
    )
    weights_dir = resolve_pack(args.weights_pack, packs.get("weights"), args.work, "weights")
    if weights_dir is None and (HERE / "weights").is_dir():
        weights_dir = HERE / "weights"

    from stratal_remote.remote_runner import (
        build_tiny_pretrained,
        run_eval_or_infer_v2,
        run_train_v2,
    )

    family = str(manifest["family"])
    base_dir: Path | None = None
    if family != "builder":
        base_info = manifest.get("base") or {}
        if args.tiny:
            num_labels = max(2, len((manifest.get("model_meta") or {}).get("classes") or []))
            base_dir = build_tiny_pretrained(
                family, args.work / f"tiny_{family}", num_labels=num_labels
            )
        elif base_info.get("source") == "weights_pack" and weights_dir is not None:
            base_dir = (
                weights_dir / "weights" if (weights_dir / "weights").is_dir() else weights_dir
            )
        elif base_info.get("repo_id") and base_info.get("files"):
            base_dir = download_hub_base(base_info, args.work / "base")
        else:
            fail("No Hub base or weights pack configured for this pretrained family.")

    kind = str(manifest["kind"])
    if kind == "train":
        outcome = run_train_v2(
            manifest=manifest,
            data_root=data_root,
            weights_dir=weights_dir,
            base_dir=base_dir,
            work_dir=args.work,
            out_dir=args.out,
            resume=args.resume,
            tiny=args.tiny,
            requested_device=args.device,
            say=say,
            max_steps_override=args.max_steps,
        )
    else:
        outcome = run_eval_or_infer_v2(
            mode=kind,
            manifest=manifest,
            data_root=data_root,
            weights_dir=weights_dir,
            base_dir=base_dir,
            out_dir=args.out,
            tiny=args.tiny,
            requested_device=args.device,
            say=say,
        )

    if outcome["archive"] is not None:
        say(
            f"Done. Upload {outcome['archive'].name} (or drop it into .\\imports\\) for "
            f"bundle {manifest['bundle_id']}."
        )
    else:
        say(
            f"Done (output > 190 MB). Copy {args.out} into .\\remote\\{manifest['bundle_id']}\\ "
            "and use Models -> Import remote result -> Folder."
        )


if __name__ == "__main__":
    main()
