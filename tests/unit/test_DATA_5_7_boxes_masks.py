"""DATA-5.7: boxes_masks dataset ingest (COCO & YOLO), validation, preprocess, split, and purge."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from PIL import Image

from stratal.data import clean, ingest, preprocess, split_stage
from stratal.data.boxes_ingest import BoxesIngest
from stratal.data.clean import CleanConfig
from stratal.data.dataset_types import validate_boxes_masks
from stratal.data.ingest import IngestConfig
from stratal.data.preprocess import PreprocessConfig
from stratal.data.records import BOXES_MASKS, classes_of, has_masks_of
from stratal.data.split_stage import SplitConfig
from stratal.data.versioning import derive_version_identity
from stratal.mon.sink import LogSink
from stratal.storage.blobs import BlobStore
from stratal.storage.derivations import MemoryDerivationCache
from stratal.storage.manifest import STATUS_ACCEPTED, STATUS_REJECTED, iter_rows


def _make_image(path: Path, size: tuple[int, int], color: tuple[int, int, int]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, color).save(path, format="PNG")


def _make_coco_source(root: Path, *, include_bad: bool = True) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    images_meta: list[dict[str, Any]] = []
    anns: list[dict[str, Any]] = []
    ann_id = 1
    for i in range(12):
        fname = f"img_{i:03d}.png"
        _make_image(root / fname, (128, 96), ((i * 21) % 255, (i * 47) % 255, (i * 73) % 255))
        images_meta.append({"id": i + 1, "file_name": fname, "width": 128, "height": 96})
        cat = 10 if i < 8 else 20
        anns.append(
            {
                "id": ann_id,
                "image_id": i + 1,
                "category_id": cat,
                "bbox": [10.0, 12.0, 40.0, 30.0],
                "area": 1200.0,
                "iscrowd": 0,
                "segmentation": [[10.0, 12.0, 50.0, 12.0, 50.0, 42.0, 10.0, 42.0]],
            }
        )
        ann_id += 1

    if include_bad:
        _make_image(root / "bad_box.png", (128, 96), (10, 20, 30))
        images_meta.append({"id": 100, "file_name": "bad_box.png", "width": 128, "height": 96})
        anns.append(
            {"id": ann_id, "image_id": 100, "category_id": 10, "bbox": [100.0, 10.0, 50.0, 20.0]}
        )
        ann_id += 1

        _make_image(root / "bad_cls.png", (128, 96), (40, 50, 60))
        images_meta.append({"id": 101, "file_name": "bad_cls.png", "width": 128, "height": 96})
        anns.append(
            {"id": ann_id, "image_id": 101, "category_id": 999, "bbox": [10.0, 10.0, 20.0, 20.0]}
        )
        ann_id += 1

    coco = {
        "images": images_meta,
        "annotations": anns,
        "categories": [{"id": 10, "name": "cat"}, {"id": 20, "name": "dog"}],
    }
    (root / "annotations.json").write_text(json.dumps(coco), encoding="utf-8")
    return root


def test_DATA_5_7_coco_ingest_preprocess_and_split(tmp_path: Path) -> None:
    src = _make_coco_source(tmp_path / "coco_src", include_bad=True)
    data_dir = tmp_path / "data"
    cfg = IngestConfig(min_size=32, boxes=BoxesIngest())

    r1 = ingest.run_ingest(
        source=src,
        data_dir=data_dir,
        config=cfg,
        derive=derive_version_identity,
        sink=LogSink(),
    )
    r2 = ingest.run_ingest(
        source=src,
        data_dir=data_dir,
        config=cfg,
        derive=derive_version_identity,
        sink=LogSink(),
    )
    assert r1.record.version_id == r2.record.version_id
    assert r1.record.dtype == BOXES_MASKS

    manifest0 = data_dir / r1.record.manifest_relpath
    assert classes_of(manifest0) == ("cat", "dog")
    assert has_masks_of(manifest0) is True

    rows0 = list(iter_rows(manifest0))
    by_key = {str(r["row_key"]): r for r in rows0}
    assert by_key["bad_box.png"]["status"] == STATUS_REJECTED
    assert by_key["bad_box.png"]["reason_code"] == "invalid_box"
    assert by_key["bad_cls.png"]["status"] == STATUS_REJECTED
    assert by_key["bad_cls.png"]["reason_code"] == "unknown_class"
    assert by_key["img_000.png"]["status"] == STATUS_ACCEPTED
    assert by_key["img_000.png"]["num_boxes"] == 1
    assert isinstance(by_key["img_000.png"]["mask_sha256"], str)

    blobs = BlobStore(data_dir)
    val_rep = validate_boxes_masks(rows0, blobs.exists, num_classes=2, require_masks=True)
    assert val_rep.is_valid
    assert val_rep.valid == 12

    cache = MemoryDerivationCache()
    c_res = clean.run_clean(
        parent_manifest=manifest0,
        parent_version_id=r1.record.version_id,
        data_dir=data_dir,
        config=CleanConfig(phash_max_distance=0),
        derive=derive_version_identity,
        sink=LogSink(),
        cache=cache,
    )
    manifest1 = data_dir / c_res.record.manifest_relpath
    assert classes_of(manifest1) == ("cat", "dog")
    assert has_masks_of(manifest1) is True

    p_res = preprocess.run_preprocess(
        parent_manifest=manifest1,
        parent_version_id=c_res.record.version_id,
        data_dir=data_dir,
        config=PreprocessConfig(max_side=64),
        derive=derive_version_identity,
        sink=LogSink(),
        cache=cache,
    )
    manifest2 = data_dir / p_res.record.manifest_relpath
    assert classes_of(manifest2) == ("cat", "dog")
    assert has_masks_of(manifest2) is True

    p_rows = [r for r in iter_rows(manifest2) if r["status"] == STATUS_ACCEPTED]
    assert p_rows
    first = p_rows[0]
    assert first["derived_width"] == 64
    assert first["derived_height"] == 48
    assert first["derived_mask_sha256"] != first["mask_sha256"]
    assert blobs.exists(str(first["mask_sha256"]))
    with Image.open(blobs.path_for(str(first["derived_mask_sha256"]))) as m_img:
        assert m_img.size == (64, 48)
        # Nearest-neighbor preserves exact discrete class indices {0, 1}
        assert set(m_img.getdata()).issubset({0, 1})  # type: ignore[arg-type]

    s_res = split_stage.run_split(
        parent_manifest=manifest2,
        parent_version_id=p_res.record.version_id,
        data_dir=data_dir,
        config=SplitConfig(
            train=0.6, val=0.2, test=0.2, seed=42, leakage_distance=0, stratum_keys=()
        ),
        derive=derive_version_identity,
        sink=LogSink(),
        previous=None,
        dtype=BOXES_MASKS,
    )
    manifest3 = data_dir / s_res.record.manifest_relpath
    assert classes_of(manifest3) == ("cat", "dog")
    s_rows = [r for r in iter_rows(manifest3) if r["status"] == STATUS_ACCEPTED]
    assert {r["split"] for r in s_rows} == {"train", "val", "test"}


def test_DATA_5_7_yolo_ingest_and_mask_validation_errors(tmp_path: Path) -> None:
    src = tmp_path / "yolo_src"
    src.mkdir()
    (src / "classes.txt").write_text("apple\nbanana\n", encoding="utf-8")
    _make_image(src / "good.png", (64, 64), (10, 100, 10))
    (src / "good.txt").write_text("0 0.5 0.5 0.4 0.4\n", encoding="utf-8")
    (src / "masks").mkdir()
    Image.new("L", (64, 64), 1).save(src / "masks" / "good.png", format="PNG")

    _make_image(src / "wrong_mask.png", (64, 64), (20, 100, 10))
    (src / "wrong_mask.txt").write_text("1 0.5 0.5 0.2 0.2\n", encoding="utf-8")
    Image.new("L", (32, 32), 2).save(src / "masks" / "wrong_mask.png", format="PNG")

    _make_image(src / "no_mask.png", (64, 64), (30, 100, 10))
    (src / "no_mask.txt").write_text("0 0.5 0.5 0.3 0.3\n", encoding="utf-8")

    data_dir = tmp_path / "data"
    cfg = IngestConfig(min_size=32, boxes=BoxesIngest(format="yolo", require_masks=True))
    res = ingest.run_ingest(
        source=src,
        data_dir=data_dir,
        config=cfg,
        derive=derive_version_identity,
        sink=LogSink(),
    )
    rows = {str(r["row_key"]): r for r in iter_rows(data_dir / res.record.manifest_relpath)}
    assert rows["good.png"]["status"] == STATUS_ACCEPTED
    assert rows["wrong_mask.png"]["reason_code"] == "mask_size_mismatch"
    assert rows["no_mask.png"]["reason_code"] == "missing_mask"


def test_DATA_5_7_purge_keeps_live_mask_blobs(tmp_path: Path) -> None:
    """Purge blob sweep marks mask_sha256 and derived_mask_sha256 live (DATA-5.7, ADR-0033)."""
    import pyarrow as pa  # pyright: ignore[reportMissingTypeStubs]

    from stratal.purge.sweep import _mark_manifest  # pyright: ignore[reportPrivateUsage]

    source = _make_coco_source(tmp_path / "src_purge", include_bad=False)
    data_dir = tmp_path / "data_purge"
    ing = ingest.run_ingest(
        source=source,
        data_dir=data_dir,
        config=IngestConfig(min_size=32, boxes=BoxesIngest()),
        derive=derive_version_identity,
        sink=LogSink(),
    )
    ing_manifest = data_dir / ing.record.manifest_relpath
    prep = preprocess.run_preprocess(
        parent_manifest=ing_manifest,
        parent_version_id=ing.record.version_id,
        data_dir=data_dir,
        config=PreprocessConfig(max_side=48),
        derive=derive_version_identity,
        sink=LogSink(),
        cache=MemoryDerivationCache(),
    )
    prep_manifest = data_dir / prep.record.manifest_relpath

    mask_shas: set[str] = set()
    derived_mask_shas: set[str] = set()
    for r in iter_rows(prep_manifest):
        if r.get("mask_sha256"):
            mask_shas.add(str(r["mask_sha256"]))
        if r.get("derived_mask_sha256"):
            derived_mask_shas.add(str(r["derived_mask_sha256"]))
    assert mask_shas and derived_mask_shas

    orphan = "0" * 64
    pa_mod: Any = pa
    on_disk: Any = pa_mod.array(
        sorted(mask_shas | derived_mask_shas | {orphan}),
        type=pa_mod.string(),
    )
    marked: set[str] = set()
    _mark_manifest(prep_manifest, on_disk, marked)

    assert mask_shas <= marked
    assert derived_mask_shas <= marked
    assert orphan not in marked
