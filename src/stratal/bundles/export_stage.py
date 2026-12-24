"""The ``bundle`` stage: an image LoRA's remote-offload bundle (IMG-1.4, ADR-0027 rules 1–10).

On the CPU queue. It writes the split's accepted, captioned train rows and its first 64 test
rows as 512 px centre squares (JPEG 92, numbered, no metadata), their captions, the
attribution, the pinned requirements, ``run.py``, ``stratal_lora/`` (``stratal.image``'s
self-contained modules, copied unchanged), a README and ``manifest.json`` with every file's
SHA-256; zips them to ``bundles/<remote run>.zip``; scans the zip (rule 7: a finding fails
the job); and records the ``remote_runs`` row.
"""

import hashlib
import json
import os
import shutil
import zipfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast

from sqlalchemy.orm import Session

from stratal.bundles.allow import scan_zip
from stratal.bundles.config import (
    BUNDLE_FORMAT,
    JPEG_QUALITY,
    MODULES,
    REQUIREMENTS,
    SIZE,
    STAGE,
    VALIDATION_ROWS,
    BundleStageConfig,
)
from stratal.core.errors import StratalError
from stratal.db.models import Dataset, ModelVersion, RemoteRun
from stratal.image import lora_state
from stratal.image.encode_stage import split_rows
from stratal.mon.events import MetricValue
from stratal.pretrained.catalog import get_model
from stratal.runtime.stages import StageResult, StageRun
from stratal.storage.blobs import BlobStore

FILES = Path(__file__).parent / "files"
IMAGE_DIR = Path(lora_state.__file__).parent
MB = 2**20


def bundle_path(data_dir: Path, remote_run_id: str) -> Path:
    return data_dir / "bundles" / f"{remote_run_id}.zip"


def square_jpeg(source: Path, target: Path) -> bool:
    """The centre square at 512 px, JPEG 92, without metadata; whether it was enlarged."""
    from PIL import Image

    with Image.open(source) as opened:
        image = opened.convert("RGB")
    side = min(image.size)
    left, top = (image.width - side) // 2, (image.height - side) // 2
    image = image.crop((left, top, left + side, top + side))
    enlarged = side < SIZE
    image = image.resize((SIZE, SIZE), resample=Image.Resampling.BICUBIC)  # pyright: ignore[reportUnknownMemberType]
    image.save(target, format="JPEG", quality=JPEG_QUALITY)
    return enlarged


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def readme(bundle_id: str, images: int, minutes: int) -> str:
    folder = bundle_id.replace("_", "-")
    return f"""# Stratal image LoRA bundle {bundle_id}

{images:,} training images and their captions, to train a LoRA of Stable Diffusion 1.5 on a
free GPU, then bring the result back to Stratal. About {minutes} minutes on a T4.

## On Kaggle

1. Datasets → **New dataset**: upload this zip.
2. A new notebook: add the dataset; **Accelerator: GPU T4**; **Internet on** (to fetch SD 1.5).
3. Run, in one cell (two lines):

   ```
   !cp -r /kaggle/input/{folder} /kaggle/working/bundle
   !cd /kaggle/working/bundle && pip install -q -r requirements.txt && python run.py
   ```

4. Download **output.zip** from the notebook's Output (in `/kaggle/working/bundle/`).

## On Colab

The quickest way: Stratal's export page offers a **Colab notebook** for this bundle. Open it
in Colab and **Run all**; it finds this zip in your Drive (or asks for it), trains, and
downloads `{bundle_id}-output.zip` for Stratal's drop folder. By hand:

1. Put the zip in Google Drive; a new notebook; **Runtime → Change runtime type → T4 GPU**.
2. Mount Drive and unzip (if the zip is in a folder of Drive, add the folder to the path):

   ```
   from google.colab import drive; drive.mount("/content/drive")
   !unzip -q /content/drive/MyDrive/{bundle_id}.zip -d /content/bundle
   ```

3. `!cd /content/bundle && pip install -q -r requirements.txt && python run.py`
   (Colab ships an old torchao that the pinned PEFT refuses; `run.py` stops and says so.
   Then run `!pip uninstall -y torchao` and step 3 again.)
4. After a disconnect: run step 3 again with `python run.py --resume`; checkpoints are in `work/`.
5. Download **output.zip** from `/content/bundle/`.

## Then

Upload **output.zip** on Stratal: **Models → Import LoRA…**, bundle `{bundle_id}`. Stratal checks
it (its files, its shapes, its values, one test image) before registering it.

`run.py` checks this folder's files against `manifest.json`, downloads SD 1.5 at the pinned
revision and checks every file's hash, and refuses to start where 8-bit AdamW cannot run
or where an installed package breaks the pinned ones (it names the package and the fix).
"""


def attribution(slug: str, base_display: str, base_licence: str) -> str:
    return f"""Attribution for this bundle

Images and captions: Stratal's dataset "{slug}". Stratal did not record this dataset's
licence when it was ingested: the images keep the licences of their source, and the person
who made this bundle is responsible for using them within those licences.

Captions: written by Stratal's label stage with Florence-2-base (MIT licence).

Base model: {base_display}, under the {base_licence} licence
(https://huggingface.co/spaces/CompVis/stable-diffusion-license). The licence restricts how
the model and anything derived from it may be used, including this LoRA: among other
things, not to break the law, harm minors, spread false information meant to harm, or
generate content that discriminates against or harasses people. Read the licence before
using the result.
"""


def run_bundle(run: StageRun) -> StageResult:
    config = BundleStageConfig.model_validate(run.config)
    ctx = run.ctx
    lora = dict(config.lora)
    base = get_model(str(lora.get("base", "sd-1.5")))
    rows = split_rows(run, config.split_version_id)
    train, validation = rows.train, rows.validation[:VALIDATION_ROWS]
    if not train or not validation:
        raise StratalError(
            f"{config.split_version_id} has {len(train)} captioned train rows and "
            f"{len(validation)} test rows; a bundle needs both.",
            suggested_action="Export from a split with captioned train and test rows.",
        )
    with Session(run.engine) as session:
        from stratal.data import registry

        version = registry.get_version(session, config.split_version_id)
        dataset = session.get(Dataset, version.dataset_id)
        slug = dataset.slug if dataset is not None else "dataset"
    blobs = BlobStore(run.data_dir)
    target = bundle_path(run.data_dir, config.remote_run_id)
    staging = target.with_name(f".{target.stem}.d")
    shutil.rmtree(staging, ignore_errors=True)
    (staging / "images").mkdir(parents=True)
    (staging / "validation").mkdir()
    (staging / "stratal_lora").mkdir()
    total = len(train) + len(validation)
    captions: list[dict[str, str]] = []
    upscaled = done = 0
    for folder, part in (("images", train), ("validation", validation)):
        for n, row in enumerate(part, start=1):
            name = f"{folder}/{n}.jpg"
            upscaled += square_jpeg(blobs.path_for(row.sha256), staging / name)
            captions.append({"file": name, "caption": row.caption})
            done += 1
            if done % 50 == 0 or done == total:
                ctx.raise_if_cancelled()
                ctx.emit(
                    stage=STAGE,
                    substage="images",
                    message=f"Writing images · {done:,} of {total:,} · 512 px centre squares, "
                    "JPEG 92",
                    step=done,
                    total=total,
                )
    (staging / "captions.jsonl").write_text(
        "".join(json.dumps(c, ensure_ascii=False) + "\n" for c in captions), encoding="utf-8"
    )
    (staging / "requirements.txt").write_text(
        "".join(f"{name}=={pin}\n" for name, pin in REQUIREMENTS.items()), encoding="utf-8"
    )
    shutil.copyfile(FILES / "run.py", staging / "run.py")
    (staging / "stratal_lora" / "__init__.py").write_text(
        '"""Stratal\'s image LoRA training code, copied unchanged (ADR-0027 rule 4)."""\n',
        encoding="utf-8",
    )
    for module in MODULES:
        shutil.copyfile(IMAGE_DIR / f"{module}.py", staging / "stratal_lora" / f"{module}.py")
    chosen = lora.get("target_modules")
    groups = (
        [str(g) for g in cast(list[Any], chosen)] if isinstance(chosen, list) else ["attention"]
    )
    parent: dict[str, str] | None = None
    if lora.get("init_from"):  # ADR-0026 Addendum A4: the adapter the remote run continues
        with Session(run.engine) as session:
            row = session.get(ModelVersion, str(lora["init_from"]))
            weights = row.weights_path if row is not None else None
        if not weights:
            raise StratalError(
                f"{lora['init_from']}, the adapter to continue, has no weights now.",
                suggested_action="Export again from the base, or from another adapter.",
            )
        (staging / "parent").mkdir()
        shutil.copyfile(
            run.data_dir / weights / "adapter_model.safetensors",
            staging / "parent" / "adapter_model.safetensors",
        )
        parent = {"version_id": str(lora["init_from"]), "file": "parent/adapter_model.safetensors"}
    steps = (len(train) // int(lora["batch_size"])) * int(lora["epochs"])  # pyright: ignore[reportArgumentType]
    (staging / "README.md").write_text(
        readme(config.remote_run_id, len(train), max(1, round(steps * 0.6 / 60))),
        encoding="utf-8",
    )
    (staging / "ATTRIBUTION.txt").write_text(
        attribution(slug, base.display, base.licence), encoding="utf-8"
    )
    listed = sorted(p for p in staging.rglob("*") if p.is_file())
    manifest: dict[str, Any] = {
        "bundle_id": config.remote_run_id,
        "format": BUNDLE_FORMAT,
        "split_version_id": config.split_version_id,
        "dataset": slug,
        "rows": {"train": len(train), "validation": len(validation), "upscaled": upscaled},
        "config": lora,
        "seed": lora["seed"],
        "base": {
            "model": f"{base.name}@{base.revision}",
            "repo_id": base.repo_id,
            "revision": base.revision,
            "files": [
                {"path": f.path, "size": f.size, "sha256": f.sha256, "git_oid": f.git_oid}
                for f in base.files
            ],
        },
        "adapter": {
            "rank": lora["rank"],
            "alpha": lora["alpha"],
            "target_modules": list(lora_state.modules_for(groups)),
            "tensor_names": "base_model.model.<module>.lora_{A,B}.weight",
        },
        "parent": parent,
        "stratal_commit": os.environ.get("GIT_COMMIT", "unknown"),
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "files": [
            {
                "path": p.relative_to(staging).as_posix(),
                "bytes": p.stat().st_size,
                "sha256": sha256(p),
            }
            for p in listed
        ],
    }
    (staging / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    ctx.emit(stage=STAGE, substage="zip", message=f"Zipping {len(listed) + 1:,} files")
    partial = target.with_name(f".{target.name}.part")
    with zipfile.ZipFile(partial, "w", zipfile.ZIP_STORED) as bundle:
        for p in [staging / "manifest.json", *listed]:
            bundle.write(p, p.relative_to(staging).as_posix())
    shutil.rmtree(staging, ignore_errors=True)
    problems = scan_zip(partial, extra=[str(run.data_dir)])
    if problems:
        partial.unlink(missing_ok=True)
        listing = "; ".join(f"{p.path}: {p.why}" for p in problems[:5])
        raise StratalError(
            f"The bundle failed its scan (ADR-0027 rule 7): {listing}.",
            suggested_action="Nothing was offered for download. Report this: it is a bug.",
        )
    os.replace(partial, target)
    size, digest = target.stat().st_size, sha256(target)
    ctx.emit(
        stage=STAGE,
        substage="scan",
        message="Checked: no weights, settings, certificates or host paths in any file "
        "(ADR-0027 rule 7)",
    )
    with Session(run.engine) as session, session.begin():
        row = session.get(RemoteRun, config.remote_run_id)
        if row is None:
            row = RemoteRun(id=config.remote_run_id)
            session.add(row)
        row.export_job_id = ctx.job_id
        row.dataset_version_id = config.split_version_id
        row.config = lora
        row.seed = int(lora["seed"])  # pyright: ignore[reportArgumentType]
        row.base_model = f"{base.name}@{base.revision}"
        row.bundle_path = target.relative_to(run.data_dir).as_posix()
        row.bundle_bytes = size
        row.bundle_sha256 = digest
        row.state = "exported"
    metrics: dict[str, MetricValue] = {
        "remote_run_id": config.remote_run_id,
        "bundle_bytes": size,
        "train_rows": len(train),
        "validation_rows": len(validation),
        "upscaled": upscaled,
        "files": len(listed) + 1,
    }
    ctx.emit(
        stage=STAGE,
        substage="done",
        message=f"Bundle {config.remote_run_id}.zip: {size / MB:.1f} MB, {len(train):,} train "
        f"and {len(validation)} validation images",
        metrics=metrics,
    )
    return StageResult(metrics=metrics)
