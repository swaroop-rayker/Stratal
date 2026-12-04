# pyright: basic, reportMissingImports=false
# PyTorch, diffusers and transformers are installed only in the GPU image.
"""The before/after report of an image LoRA (IMG-1.3, OC-19, ADR-0026 rules 22–25).

Up to 100 accepted test-split captions of the run's split (the first by row key), each with
``seeds`` seeds, are generated twice with the same settings: by SD 1.5 with the LoRA turned
off (the base), then on. CLIP ViT-B/32 scores each image against its prompt (OC-19's "CLIP
score") and against the real photo of that caption. The owner's
:func:`~stratal.eval.img_compare.compare_generations` gives the means, the paired
difference with its interval and the counts; an 8-prompt grid shows base above LoRA.

The report is an ``eval_reports`` row of kind ``img_compare`` on the split, with
``model_version_id`` the adapter; the grid is ``reports/<id>/grid.jpg``. The 400 images
themselves are not kept.
"""

import math
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from sqlalchemy.orm import Session

from stratal.core.errors import StratalError
from stratal.db.models import EvalReport, ModelVersion
from stratal.eval.img_compare import GenerationComparison, MeasureComparison, PairScore
from stratal.eval.img_compare_config import ImgCompareConfig
from stratal.image.config import BASE, SCHEDULER
from stratal.image.generate import GeneratedImage, GenerationSpec, generate_batches
from stratal.label.models import ClipEncoder, ModelInfo
from stratal.mon.events import MetricValue
from stratal.pretrained.catalog import get_model, local_path
from stratal.pretrained.status import models_dir
from stratal.runtime.gpu_lease import gpu_lease
from stratal.runtime.stages import StageResult, StageRun
from stratal.storage.blobs import BlobStore
from stratal.storage.manifest import STATUS_ACCEPTED, iter_rows

STAGE = "img_compare"
CLIP_MODEL = "clip-vit-b-32-laion2b"
GRID_PROMPTS = 8
THUMB = 256
VRAM_FRACTION = 0.85
ESTIMATE_MB = 3700.0
"""SD 1.5 at a batch of 2 (S-14) and CLIP ViT-B/32 in fp16."""
MB = 2**20
Compare = Callable[..., GenerationComparison]
OpenClip = Callable[[Path], ClipEncoder]


@dataclass(frozen=True)
class Prompt:
    index: int
    row_key: str
    caption: str
    photo_sha256: str


def report_prompts(run: StageRun, split_version_id: str, count: int) -> list[Prompt]:
    from stratal.data import registry

    with Session(run.engine) as session:
        _, manifest = registry.manifest_for(session, run.data_dir, split_version_id)
    columns = ["row_key", "status", "split", "derived_sha256", "caption"]
    rows = sorted(
        (str(r["row_key"]), str(r["caption"]), str(r["derived_sha256"]))
        for r in iter_rows(manifest, columns=columns)
        if r["status"] == STATUS_ACCEPTED
        and r["split"] == "test"
        and r["caption"]
        and r["derived_sha256"]
    )
    return [Prompt(i, key, caption, sha) for i, (key, caption, sha) in enumerate(rows[:count])]


def cosine(a: Sequence[float], b: Sequence[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    norm = math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b))
    return dot / norm if norm else 0.0


def measure_view(m: MeasureComparison | None) -> dict[str, Any] | None:
    return None if m is None else dict(m.__dict__)


def make_grid(rows: list[list[Any]], path: Path) -> None:
    """Base above, LoRA below, one column per prompt, 256 px squares."""
    from PIL import Image

    columns = max((len(r) for r in rows), default=0)
    canvas = Image.new("RGB", (max(1, columns) * THUMB, len(rows) * THUMB), "white")
    for r, images in enumerate(rows):
        for c, image in enumerate(images):
            canvas.paste(image.resize((THUMB, THUMB)), (c * THUMB, r * THUMB))
    path.parent.mkdir(parents=True, exist_ok=True)
    staging = path.with_name(f".{path.name}.part")
    canvas.save(staging, format="JPEG", quality=88)
    staging.replace(path)


@dataclass
class _Models:
    pipe: Any
    clip: ClipEncoder
    _info: ModelInfo

    @property
    def info(self) -> ModelInfo:
        return self._info

    def close(self) -> None:
        import gc

        import torch

        self.clip.close()
        self.pipe = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def open_clip(data_dir: Path) -> ClipEncoder:
    from stratal.label.hf import load_clip

    return load_clip(CLIP_MODEL, models_dir(data_dir), dtype="fp16")


def make_img_compare_runner(
    compare: Compare, open_clip_: OpenClip
) -> Callable[[StageRun], StageResult]:
    def _run(run: StageRun) -> StageResult:
        return run_img_compare(run, compare=compare, open_clip_=open_clip_)

    return _run


def run_img_compare(run: StageRun, *, compare: Compare, open_clip_: OpenClip) -> StageResult:
    import torch

    from stratal.image.generate_stage import check_adapter, load_pipeline
    from stratal.label.hf import TorchGpu
    from stratal.label.vram import VramManager

    config = ImgCompareConfig.model_validate(run.config)
    ctx = run.ctx
    with Session(run.engine) as session:
        adapter = check_adapter(session, run.data_dir, config.adapter_version_id, BASE)
        version = session.get(ModelVersion, config.adapter_version_id)
        split_id = version.dataset_version_id if version is not None else None
    if split_id is None:
        raise StratalError(
            f"{config.adapter_version_id} has no split version to take captions from."
        )
    prompts = report_prompts(run, split_id, config.prompts)
    if len(prompts) * config.seeds < 2:
        raise StratalError(
            f"{split_id} has {len(prompts)} captioned test rows, which with {config.seeds} "
            "seed(s) make fewer than the 2 pairs a comparison needs.",
            suggested_action="Use more seeds, or train on a split with more test rows.",
        )
    base = get_model(BASE)
    model_dir = local_path(models_dir(run.data_dir), BASE)
    blobs = BlobStore(run.data_dir)
    seeds = [config.seed + s for s in range(config.seeds)]
    scores: dict[str, dict[tuple[int, int], tuple[float, float]]] = {"base": {}, "lora": {}}
    grid: dict[str, list[Any]] = {"base": [], "lora": []}
    total = 2 * len(prompts)
    started = time.monotonic()
    with gpu_lease(run.engine, holder=f"{ctx.job_id}/{STAGE}", wait_s=60):
        torch.cuda.set_per_process_memory_fraction(VRAM_FRACTION)
        torch.cuda.reset_peak_memory_stats()
        manager = VramManager(TorchGpu(), sink=ctx, stage=STAGE)
        name = (
            f"SD 1.5 (fp16) + LoRA {adapter.lineage_name or adapter.version_id}, and CLIP ViT-B/32"
        )
        info = ModelInfo(base.name, base.revision, name, "fp16")
        models = manager.load(
            lambda: _Models(load_pipeline(model_dir, adapter), open_clip_(run.data_dir), info),
            name=name,
            estimate_mb=ESTIMATE_MB,
        )
        try:
            texts = models.clip.encode_texts([p.caption for p in prompts])
            from PIL import Image

            photos = []
            for p in prompts:
                with Image.open(blobs.path_for(p.photo_sha256)) as photo:
                    photos.append(models.clip.encode_images([photo.convert("RGB")])[0])
            done = 0
            for side in ("base", "lora"):
                if side == "base":
                    models.pipe.unet.disable_adapters()
                else:
                    models.pipe.unet.enable_adapters()
                for p in prompts:
                    spec = GenerationSpec(
                        p.caption,
                        "",
                        config.seed,
                        config.seeds,
                        config.steps,
                        config.guidance,
                        config.size,
                    )
                    images: list[GeneratedImage] = generate_batches(
                        models.pipe, spec, on_step=lambda d, n: None, should_stop=ctx.should_stop
                    )
                    if not images:
                        ctx.raise_if_cancelled()
                    vectors = models.clip.encode_images([g.image for g in images])
                    for g, vector in zip(images, vectors, strict=True):
                        scores[side][(p.index, g.seed)] = (
                            cosine(vector, texts[p.index]),
                            cosine(vector, photos[p.index]),
                        )
                    if p.index < GRID_PROMPTS:
                        grid[side].append(images[0].image)
                    done += 1
                    ctx.emit(
                        stage=STAGE,
                        substage=side,
                        message=f"{'Base' if side == 'base' else 'LoRA'} · prompt {p.index + 1} of "
                        f"{len(prompts)} · {len(seeds)} seeds",
                        step=done,
                        total=total,
                    )
            peak_mb = torch.cuda.max_memory_reserved() / MB
        finally:
            manager.unload()
    keys = sorted(scores["base"])
    to_prompt = [
        PairScore(i, s, scores["base"][(i, s)][0], scores["lora"][(i, s)][0]) for i, s in keys
    ]
    to_photo = [
        PairScore(i, s, scores["base"][(i, s)][1], scores["lora"][(i, s)][1]) for i, s in keys
    ]
    result = compare(to_prompt, to_photo)
    seconds = time.monotonic() - started
    report = {
        "adapter_version_id": config.adapter_version_id,
        "adapter": adapter.lineage_name,
        "base_model": f"{base.name}@{base.revision}",
        "split_version_id": split_id,
        "clip_model": CLIP_MODEL,
        "settings": {**config.model_dump(mode="json"), "scheduler": SCHEDULER},
        "prompts": [
            {"index": p.index, "row_key": p.row_key, "caption": p.caption} for p in prompts
        ],
        "seeds": seeds,
        "to_prompt": measure_view(result.to_prompt),
        "to_photo": measure_view(result.to_photo),
        "pairs": [
            {
                "prompt": i,
                "seed": s,
                "base": round(scores["base"][(i, s)][0], 6),
                "lora": round(scores["lora"][(i, s)][0], 6),
                "base_photo": round(scores["base"][(i, s)][1], 6),
                "lora_photo": round(scores["lora"][(i, s)][1], 6),
            }
            for i, s in keys
        ],
        "note": "Each (prompt, seed) is one pair; two seeds of one prompt are not independent, "
        "so the interval is somewhat too narrow (compare_generations, rule 6).",
        "seconds": round(seconds, 1),
        "peak_vram_reserved_mb": round(peak_mb, 1),
    }
    with Session(run.engine) as session, session.begin():
        row = EvalReport(
            version_id=split_id,
            kind="img_compare",
            report=report,
            job_id=ctx.job_id,
            model_version_id=config.adapter_version_id,
        )
        session.add(row)
        session.flush()
        report_id = row.id
        grid_path = run.data_dir / "reports" / str(report_id) / "grid.jpg"
        make_grid([grid["base"], grid["lora"]], grid_path)
        row.report = {**report, "grid": grid_path.relative_to(run.data_dir).as_posix()}
    diff = result.to_prompt.mean_difference
    metrics: dict[str, MetricValue] = {
        "report_id": report_id,
        "pairs": result.to_prompt.pairs,
        "mean_base": round(result.to_prompt.base_mean, 5),
        "mean_lora": round(result.to_prompt.lora_mean, 5),
        "mean_difference": round(diff, 5),
        "ci_low": round(result.to_prompt.ci_low, 5),
        "ci_high": round(result.to_prompt.ci_high, 5),
        "seconds": round(seconds, 1),
    }
    ctx.emit(
        stage=STAGE,
        substage="report",
        message=f"Stored before/after report {report_id}: CLIP score to the prompt, "
        f"LoRA minus base {diff:+.4f} (95 % {result.to_prompt.ci_low:+.4f} to "
        f"{result.to_prompt.ci_high:+.4f}) over "
        f"{result.to_prompt.pairs} pairs; better {result.to_prompt.better}, same "
        f"{result.to_prompt.same}, worse {result.to_prompt.worse}",
        metrics=metrics,
    )
    return StageResult(output_version_id=split_id, metrics=metrics)
