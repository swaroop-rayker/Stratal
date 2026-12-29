"""Prepare ``sources/coco1k-boxes`` and ``sources/coco10k-boxes`` from COCO 2017 annotations.

Joins ``sources/coco-annotations/annotations_trainval2017.zip`` (``instances_train2017.json``)
against the real COCO 2017 images already on disk in ``sources/coco1k`` and ``sources/coco10k``
(zero extra image downloads; ADR-0033 / M19 Option A). Uses hardlinks (with copy fallback) so
minimal extra disk space is consumed.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import zipfile
from pathlib import Path


def prepare_subset(
    *,
    instances: dict[str, object],
    images_dir: Path,
    out_dir: Path,
    limit: int | None = None,
) -> tuple[int, int]:
    """Filter COCO ``instances`` to images present in ``images_dir`` and write ``out_dir``."""
    out_dir.mkdir(parents=True, exist_ok=True)
    disk_files = sorted(
        p.name
        for p in images_dir.iterdir()
        if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"}
    )
    if limit is not None:
        disk_files = disk_files[:limit]
    wanted_names = set(disk_files)

    raw_images: list[dict[str, object]] = instances["images"]  # type: ignore[assignment]
    raw_anns: list[dict[str, object]] = instances["annotations"]  # type: ignore[assignment]
    raw_cats: list[dict[str, object]] = instances["categories"]  # type: ignore[assignment]

    kept_images = [img for img in raw_images if str(img["file_name"]) in wanted_names]
    kept_ids = {int(img["id"]) for img in kept_images}
    kept_anns = [ann for ann in raw_anns if int(ann["image_id"]) in kept_ids]

    for img in kept_images:
        fname = str(img["file_name"])
        src = images_dir / fname
        dst = out_dir / fname
        if not dst.exists():
            try:
                os.link(src, dst)
            except OSError:
                shutil.copy2(src, dst)

    out_json = out_dir / "annotations.json"
    out_json.write_text(
        json.dumps(
            {"images": kept_images, "annotations": kept_anns, "categories": raw_cats},
            separators=(",", ":"),
        ),
        encoding="utf-8",
    )
    return len(kept_images), len(kept_anns)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build COCO boxes & masks subsets from local images."
    )
    parser.add_argument(
        "--zip",
        type=Path,
        default=Path("sources/coco-annotations/annotations_trainval2017.zip"),
        help="Path to annotations_trainval2017.zip",
    )
    parser.add_argument("--sources", type=Path, default=Path("sources"))
    args = parser.parse_args()

    with zipfile.ZipFile(args.zip) as zf, zf.open("annotations/instances_train2017.json") as fh:
        instances = json.load(fh)

    for name in ("coco1k", "coco10k"):
        src_dir = args.sources / name
        if not src_dir.is_dir():
            continue
        out_dir = args.sources / f"{name}-boxes"
        n_img, n_ann = prepare_subset(instances=instances, images_dir=src_dir, out_dir=out_dir)
        print(f"{out_dir}: {n_img:,} images, {n_ann:,} annotations")


if __name__ == "__main__":
    main()
