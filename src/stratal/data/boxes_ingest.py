# pyright: basic
"""Boxes & masks dataset ingestion: COCO JSON and YOLO .txt + optional masks (DATA-5.7).

Pure Python + Pillow (zero PyTorch or pycocotools dependency) so ``api`` and ``worker-cpu``
can validate and ingest ``boxes_masks`` sources cleanly (ADR-0033 §1).

Each accepted row stores:
- ``annotations``: canonical JSON array of normalized boxes
  ``[{"class_id": int, "iscrowd": bool, "x1": float, "x2": float, "y1": float, "y2": float}]``
  in ``[0.0, 1.0]`` relative to image ``(width, height)``;
- ``num_boxes``: number of valid boxes on the image;
- ``mask_sha256``: optional content-addressed 8-bit single-channel (``L``) PNG semantic mask
  in ``BlobStore`` (``0 = background``, ``1..C = class_id + 1``).
"""

from __future__ import annotations

import io
import json
import math
import time
from collections import defaultdict
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from PIL import Image, ImageDraw, UnidentifiedImageError
from pydantic import BaseModel, ConfigDict, Field

from stratal.core.errors import ValidationFailed
from stratal.data.records import META_CLASSES, META_HAS_MASKS, canonical_json
from stratal.mon.sink import EventSink
from stratal.storage.blobs import BlobStore
from stratal.storage.manifest import STATUS_ACCEPTED, STATUS_REJECTED, Row

STAGE = "ingest"
_IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".gif", ".tif", ".tiff"}
_PROGRESS_EVERY = 500
_BOX_EPS = 1e-3


class BoxesIngest(BaseModel):
    """Settings for ingesting a ``boxes_masks`` folder (DATA-5.7, ADR-0033)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    format: Literal["auto", "coco", "yolo"] = Field(
        default="auto",
        description="Annotation format: 'coco' (JSON), 'yolo' (.txt + classes.txt), or 'auto'.",
    )
    annotations_file: str | None = Field(
        default=None,
        description="Optional relative path to a COCO JSON file inside the source folder.",
    )
    allow_empty_images: bool = Field(
        default=False,
        description="Accept images with zero boxes (background-only); otherwise reject as "
        "'empty_annotations'.",
    )
    rasterize_masks: bool = Field(
        default=True,
        description="Rasterize COCO polygon/RLE segmentations into content-addressed 8-bit PNG "
        "semantic masks (0 = background, 1..C = class_id + 1).",
    )
    require_masks: bool = Field(
        default=False,
        description="Reject accepted images that have no segmentation mask as 'missing_mask'.",
    )


@dataclass(frozen=True)
class ParsedBox:
    """One validated normalized bounding box."""

    x1: float
    y1: float
    x2: float
    y2: float
    class_id: int
    iscrowd: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "class_id": self.class_id,
            "iscrowd": self.iscrowd,
            "x1": round(self.x1, 6),
            "x2": round(self.x2, 6),
            "y1": round(self.y1, 6),
            "y2": round(self.y2, 6),
        }


def _normalise_box_xywh(
    x: float, y: float, w: float, h: float, *, img_w: int, img_h: int
) -> tuple[float, float, float, float] | None:
    """Validate and normalize pixel ``[x, y, w, h]`` to ``(x1, y1, x2, y2)`` in ``[0, 1]``."""
    vals = (x, y, w, h)
    if not all(
        isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) for v in vals
    ):
        return None
    if w <= 0.0 or h <= 0.0:
        return None
    x1, y1, x2, y2 = float(x), float(y), float(x + w), float(y + h)
    if x1 < -_BOX_EPS or y1 < -_BOX_EPS or x2 > img_w + _BOX_EPS or y2 > img_h + _BOX_EPS:
        return None
    nx1 = max(0.0, min(1.0, x1 / img_w))
    ny1 = max(0.0, min(1.0, y1 / img_h))
    nx2 = max(0.0, min(1.0, x2 / img_w))
    ny2 = max(0.0, min(1.0, y2 / img_h))
    if nx2 <= nx1 or ny2 <= ny1:
        return None
    return nx1, ny1, nx2, ny2


def _normalise_yolo_box(
    cx: float, cy: float, bw: float, bh: float
) -> tuple[float, float, float, float] | None:
    """Validate YOLO normalized ``(cx, cy, w, h)`` -> ``(x1, y1, x2, y2)`` in ``[0, 1]``."""
    vals = (cx, cy, bw, bh)
    if not all(math.isfinite(v) for v in vals):
        return None
    if bw <= 0.0 or bh <= 0.0:
        return None
    x1 = cx - bw / 2.0
    y1 = cy - bh / 2.0
    x2 = cx + bw / 2.0
    y2 = cy + bh / 2.0
    if x1 < -_BOX_EPS or y1 < -_BOX_EPS or x2 > 1.0 + _BOX_EPS or y2 > 1.0 + _BOX_EPS:
        return None
    nx1, ny1 = max(0.0, min(1.0, x1)), max(0.0, min(1.0, y1))
    nx2, ny2 = max(0.0, min(1.0, x2)), max(0.0, min(1.0, y2))
    if nx2 <= nx1 or ny2 <= ny1:
        return None
    return nx1, ny1, nx2, ny2


def _decode_coco_rle(rle: dict[str, Any]) -> tuple[list[int], int, int] | None:
    """Decode uncompressed or compact COCO RLE into ``(counts, height, width)``."""
    size = rle.get("size")
    counts = rle.get("counts")
    if not isinstance(size, list) or len(size) != 2:
        return None
    h, w = int(size[0]), int(size[1])
    if h <= 0 or w <= 0:
        return None
    if isinstance(counts, list):
        return [int(c) for c in counts], h, w
    if isinstance(counts, str):
        # Standard COCO compact LEB128 RLE decoding (pure Python, zero pycocotools)
        raw = counts.encode("ascii")
        out: list[int] = []
        p = 0
        m = 0
        n = len(raw)
        while p < n:
            x = 0
            k = 0
            more = True
            while more and p < n:
                c = raw[p] - 48
                x |= (c & 0x1F) << (5 * k)
                more = bool(c & 0x20)
                p += 1
                k += 1
                if not more and (c & 0x10):
                    x |= -1 << (5 * k)
            if m > 2:
                x += out[m - 2]
            out.append(x)
            m += 1
        return out, h, w
    return None


def _rasterize_coco_mask(
    anns: list[dict[str, Any]],
    *,
    width: int,
    height: int,
    cat_to_idx: dict[int, int],
) -> bytes | None:
    """Rasterize COCO polygon or RLE annotations into an 8-bit indexed PNG mask.

    Background is ``0``; class ``class_id`` is painted as ``class_id + 1`` (capped at 254).
    Larger instances are painted first so smaller foreground objects stay visible.
    """
    has_seg = any(ann.get("segmentation") for ann in anns)
    if not has_seg:
        return None
    mask = Image.new("L", (width, height), 0)
    draw = ImageDraw.Draw(mask)
    painted = False

    def _area(ann: dict[str, Any]) -> float:
        a = ann.get("area")
        if isinstance(a, (int, float)):
            return float(a)
        bbox = ann.get("bbox")
        if isinstance(bbox, list) and len(bbox) == 4:
            return float(bbox[2]) * float(bbox[3])
        return 0.0

    for ann in sorted(anns, key=_area, reverse=True):
        cat_id = ann.get("category_id")
        if not isinstance(cat_id, int) or cat_id not in cat_to_idx:
            continue
        cls_val = min(cat_to_idx[cat_id] + 1, 254)
        seg = ann.get("segmentation")
        if isinstance(seg, list):
            for poly in seg:
                if isinstance(poly, list) and len(poly) >= 6:
                    pts = [(float(poly[i]), float(poly[i + 1])) for i in range(0, len(poly) - 1, 2)]
                    draw.polygon(pts, fill=cls_val)
                    painted = True
        elif isinstance(seg, dict):
            decoded = _decode_coco_rle(seg)
            if decoded is not None:
                counts, rh, rw = decoded
                if rh == height and rw == width:
                    buf = bytearray(width * height)
                    idx = 0
                    val = 0
                    for run_len in counts:
                        if val == 1 and run_len > 0:
                            end = min(idx + run_len, len(buf))
                            buf[idx:end] = b"\x01" * (end - idx)
                        idx += run_len
                        val ^= 1
                    # COCO RLE is column-major (Fortran order)
                    rle_img = Image.frombytes("L", (height, width), bytes(buf)).transpose(
                        Image.Transpose.TRANSPOSE
                    )
                    mask.paste(cls_val, mask=rle_img.point(lambda p: 255 if p else 0))
                    painted = True
    if not painted:
        return None
    out = io.BytesIO()
    mask.save(out, format="PNG", optimize=True)
    return out.getvalue()


def _detect_format(
    source: Path, relpaths: list[str], config: BoxesIngest
) -> tuple[Literal["coco", "yolo"], str | None]:
    """Resolve annotation format and optional COCO JSON relative path."""
    if config.annotations_file:
        norm = config.annotations_file.strip().replace("\\", "/").lstrip("./")
        if not (source / norm).is_file():
            raise ValidationFailed(
                f"Annotations file {config.annotations_file!r} was not found in the source folder.",
                suggested_action="Provide a path relative to the source folder (DATA-5.7).",
            )
        return "coco", norm

    json_candidates = [
        p
        for p in relpaths
        if p.lower().endswith(".json")
        and (
            Path(p).name.lower() == "annotations.json"
            or Path(p).name.lower().startswith("instances")
        )
    ]
    if not json_candidates:
        json_candidates = [p for p in relpaths if p.lower().endswith(".json")]

    if config.format == "coco":
        if not json_candidates:
            raise ValidationFailed(
                "No COCO JSON annotations file found in the source folder.",
                suggested_action="Include annotations.json (or set boxes.annotations_file).",
            )
        return "coco", json_candidates[0]

    has_classes_txt = "classes.txt" in relpaths or any(p.endswith("/classes.txt") for p in relpaths)
    has_yolo_txt = any(
        p.lower().endswith(".txt") and Path(p).name.lower() != "classes.txt" for p in relpaths
    )
    if config.format == "yolo":
        if not has_classes_txt:
            raise ValidationFailed(
                "YOLO format requires a classes.txt file listing one class name per line.",
                suggested_action="Add classes.txt to the source folder.",
            )
        return "yolo", None

    # Auto-detect
    if json_candidates:
        return "coco", json_candidates[0]
    if has_classes_txt or has_yolo_txt:
        if not has_classes_txt:
            raise ValidationFailed(
                "Found .txt label files but no classes.txt in the source folder.",
                suggested_action="Add classes.txt (one class per line) or a COCO annotations.json.",
            )
        return "yolo", None
    raise ValidationFailed(
        "Could not detect COCO JSON or YOLO annotations in the source folder.",
        suggested_action="Include annotations.json (COCO) or classes.txt + per-image .txt files "
        "(YOLO) in the source folder (DATA-5.7).",
    )


def _reject_row(row: Row, code: str, detail: str, *paths: Path) -> Row:
    for path in sorted({str(p) for p in paths}, key=len, reverse=True):
        detail = detail.replace(path, str(row["row_key"]))
    row.update(
        status=STATUS_REJECTED, decided_at_stage=STAGE, reason_code=code, reason_detail=detail[:500]
    )
    return row


class BoxesIngestStream:
    """Stateful generator yielding ``boxes_masks`` manifest rows and metadata (DATA-5.7)."""

    def __init__(
        self,
        *,
        source: Path,
        relpaths: list[str],
        blobs: BlobStore,
        config: BoxesIngest,
        min_size: int,
        sink: EventSink,
    ) -> None:
        self.source = source
        self.blobs = blobs
        self.config = config
        self.min_size = min_size
        self.sink = sink
        self.new_blob_bytes = 0
        self.has_masks = False
        self.total_boxes = 0
        self.fmt, self.coco_file = _detect_format(source, relpaths, config)
        self.classes: list[str] = []
        self.image_relpaths: list[str] = []
        self._coco_by_path: dict[str, list[dict[str, Any]]] = {}
        self._coco_cat_to_idx: dict[int, int] = {}
        self._mask_files_by_stem: dict[str, str] = {}
        self._yolo_txt_by_stem: dict[str, str] = {}
        self._prepare(relpaths)

    def _prepare(self, relpaths: list[str]) -> None:
        if self.fmt == "coco":
            assert self.coco_file is not None
            raw = json.loads((self.source / self.coco_file).read_text(encoding="utf-8"))
            if not isinstance(raw, dict) or "images" not in raw or "categories" not in raw:
                raise ValidationFailed(
                    f"{self.coco_file} is not a valid COCO annotations object (needs 'images', "
                    "'annotations', and 'categories').",
                    suggested_action="Check the COCO JSON structure.",
                )
            cats = sorted(raw.get("categories", []), key=lambda c: int(c["id"]))
            if not cats:
                raise ValidationFailed(
                    f"{self.coco_file} has no categories.",
                    suggested_action="Include at least one category in COCO JSON.",
                )
            self.classes = [str(c["name"]) for c in cats]
            self._coco_cat_to_idx = {int(c["id"]): idx for idx, c in enumerate(cats)}

            img_id_to_file: dict[int, str] = {}
            for img in raw.get("images", []):
                fname = str(img.get("file_name", "")).replace("\\", "/").lstrip("./")
                img_id_to_file[int(img["id"])] = fname

            anns_by_img: defaultdict[int, list[dict[str, Any]]] = defaultdict(list)
            for ann in raw.get("annotations", []):
                anns_by_img[int(ann["image_id"])].append(ann)

            # Match COCO file_name either by exact relative path or basename
            rel_by_basename: dict[str, str] = {}
            for p in relpaths:
                if Path(p).suffix.lower() in _IMAGE_SUFFIXES and not p.startswith("masks/"):
                    self.image_relpaths.append(p)
                    rel_by_basename[Path(p).name] = p
                elif p.startswith("masks/") and Path(p).suffix.lower() == ".png":
                    self._mask_files_by_stem[Path(p).stem] = p

            rel_set = set(self.image_relpaths)
            for img_id, fname in img_id_to_file.items():
                target = fname if fname in rel_set else rel_by_basename.get(Path(fname).name)
                if target is not None:
                    self._coco_by_path[target] = anns_by_img.get(img_id, [])
        else:
            cls_path = next(
                (p for p in relpaths if p == "classes.txt" or p.endswith("/classes.txt")),
                None,
            )
            assert cls_path is not None
            lines = [
                ln.strip()
                for ln in (self.source / cls_path).read_text(encoding="utf-8").splitlines()
                if ln.strip()
            ]
            if not lines:
                raise ValidationFailed(
                    "classes.txt is empty.",
                    suggested_action="Add at least one class name to classes.txt.",
                )
            self.classes = lines
            for p in relpaths:
                low = Path(p).suffix.lower()
                if p.startswith("masks/") and low == ".png":
                    self._mask_files_by_stem[Path(p).stem] = p
                elif low == ".txt" and Path(p).name.lower() != "classes.txt":
                    self._yolo_txt_by_stem[Path(p).stem] = p
                elif low in _IMAGE_SUFFIXES:
                    self.image_relpaths.append(p)

        self.image_relpaths.sort()
        # Check if masks exist up front (or will be rasterized from COCO segmentations)
        if self._mask_files_by_stem:
            self.has_masks = True
        elif self.fmt == "coco" and self.config.rasterize_masks:
            for anns in self._coco_by_path.values():
                if any(a.get("segmentation") for a in anns):
                    self.has_masks = True
                    break

    def metadata(self) -> dict[str, str]:
        return {
            META_CLASSES: canonical_json(self.classes),
            META_HAS_MASKS: "true" if self.has_masks else "false",
        }

    def rows(self) -> Iterator[Row]:
        total = len(self.image_relpaths)
        accepted = rejected = 0
        started = time.monotonic()
        for index, relpath in enumerate(self.image_relpaths, start=1):
            row: Row = {"row_key": relpath}
            src_path = self.source / relpath
            try:
                stored = self.blobs.put_file(src_path)
            except OSError as exc:
                yield _reject_row(row, "unreadable", f"{type(exc).__name__}: {exc}", src_path)
                rejected += 1
                continue
            if stored.created:
                self.new_blob_bytes += stored.size_bytes
            row.update(sha256=stored.sha256, size_bytes=stored.size_bytes)

            blob_path = self.blobs.path_for(stored.sha256)
            try:
                with Image.open(blob_path) as image:
                    row.update(format=image.format, width=image.width, height=image.height)
                    image.draft("RGB", (64, 64))
                    image.load()
            except UnidentifiedImageError as exc:
                yield _reject_row(row, "corrupt_image", str(exc), blob_path)
                rejected += 1
                continue
            except (OSError, SyntaxError, ValueError, Image.DecompressionBombError) as exc:
                yield _reject_row(row, "corrupt_image", f"{type(exc).__name__}: {exc}", blob_path)
                rejected += 1
                continue

            img_w, img_h = int(row["width"]), int(row["height"])
            if min(img_w, img_h) < self.min_size:
                yield _reject_row(
                    row,
                    "below_min_size",
                    f"shorter side {min(img_w, img_h)}px is below the minimum {self.min_size}px",
                )
                rejected += 1
                continue

            # Parse & validate annotations + mask
            err = self._attach_annotations(row, relpath, img_w=img_w, img_h=img_h)
            if err is not None:
                code, detail = err
                yield _reject_row(row, code, detail)
                rejected += 1
                continue

            row["status"] = STATUS_ACCEPTED
            accepted += 1
            yield row

            if index % _PROGRESS_EVERY == 0 or index == total:
                elapsed = max(time.monotonic() - started, 1e-9)
                self.sink.emit(
                    stage=STAGE,
                    substage="read_metadata",
                    message=f"Reading boxes & masks {index:,}/{total:,}",
                    step=index,
                    total=total,
                    metrics={
                        "files_per_s": round(index / elapsed, 1),
                        "accepted": accepted,
                        "rejected": rejected,
                        "boxes": self.total_boxes,
                    },
                )

    def _attach_annotations(
        self, row: Row, relpath: str, *, img_w: int, img_h: int
    ) -> tuple[str, str] | None:
        boxes: list[ParsedBox] = []
        mask_bytes: bytes | None = None
        stem = Path(relpath).stem

        if self.fmt == "coco":
            anns = self._coco_by_path.get(relpath, [])
            for ann in anns:
                cat_id = ann.get("category_id")
                if not isinstance(cat_id, int) or cat_id not in self._coco_cat_to_idx:
                    return ("unknown_class", f"COCO category_id {cat_id!r} is not in categories")
                bbox = ann.get("bbox")
                if not isinstance(bbox, list) or len(bbox) != 4:
                    return ("invalid_box", f"COCO annotation bbox {bbox!r} must have 4 numbers")
                norm = _normalise_box_xywh(
                    bbox[0], bbox[1], bbox[2], bbox[3], img_w=img_w, img_h=img_h
                )
                if norm is None:
                    return ("invalid_box", f"COCO bbox {bbox!r} is invalid for {img_w}x{img_h}")
                boxes.append(
                    ParsedBox(
                        *norm,
                        class_id=self._coco_cat_to_idx[cat_id],
                        iscrowd=bool(ann.get("iscrowd", 0)),
                    )
                )
            if self.config.rasterize_masks and anns:
                mask_bytes = _rasterize_coco_mask(
                    anns, width=img_w, height=img_h, cat_to_idx=self._coco_cat_to_idx
                )
        else:
            txt_rel = self._yolo_txt_by_stem.get(stem)
            if txt_rel is not None:
                text = (self.source / txt_rel).read_text(encoding="utf-8")
                for lineno, line in enumerate(text.splitlines(), start=1):
                    parts = line.strip().split()
                    if not parts:
                        continue
                    if len(parts) < 5:
                        return ("invalid_box", f"{txt_rel}:{lineno} needs 5 fields (cls cx cy w h)")
                    try:
                        cls_id = int(parts[0])
                        cx, cy, bw, bh = (float(parts[i]) for i in range(1, 5))
                    except ValueError:
                        return ("invalid_box", f"{txt_rel}:{lineno} has non-numeric values")
                    if cls_id < 0 or cls_id >= len(self.classes):
                        hi = len(self.classes) - 1
                        return ("unknown_class", f"{txt_rel}:{lineno} class_id {cls_id} > {hi}")
                    norm = _normalise_yolo_box(cx, cy, bw, bh)
                    if norm is None:
                        return ("invalid_box", f"{txt_rel}:{lineno} box out of [0, 1] or zero area")
                    boxes.append(ParsedBox(*norm, class_id=cls_id))

        # External PNG mask (overrides or supplements COCO/YOLO)
        ext_mask_rel = self._mask_files_by_stem.get(stem)
        if ext_mask_rel is not None:
            mask_path = self.source / ext_mask_rel
            try:
                with Image.open(mask_path) as m_img:
                    if m_img.size != (img_w, img_h):
                        return (
                            "mask_size_mismatch",
                            f"mask {ext_mask_rel} is {m_img.width}x{m_img.height}, "
                            f"expected {img_w}x{img_h}",
                        )
                    grey = m_img.convert("L")
                    buf = io.BytesIO()
                    grey.save(buf, format="PNG", optimize=True)
                    mask_bytes = buf.getvalue()
            except (OSError, ValueError, UnidentifiedImageError) as exc:
                return ("corrupt_mask", f"{ext_mask_rel}: {type(exc).__name__}: {exc}")
        elif self.config.require_masks and mask_bytes is None:
            return ("missing_mask", "no segmentation mask found for this image")

        if not boxes and mask_bytes is None and not self.config.allow_empty_images:
            return ("empty_annotations", "image has no bounding boxes or mask")

        if mask_bytes is not None:
            stored_mask = self.blobs.put_bytes(mask_bytes)
            if stored_mask.created:
                self.new_blob_bytes += stored_mask.size_bytes
            row["mask_sha256"] = stored_mask.sha256
            self.has_masks = True

        row["annotations"] = canonical_json([b.to_dict() for b in boxes])
        row["num_boxes"] = len(boxes)
        self.total_boxes += len(boxes)
        return None
