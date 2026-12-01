"""The ``caption_compare`` report: raw against refined captions by CLIP score (LABEL-1.7;
ADR-0025 rule 19). The agent's plumbing around the owner's
:func:`~stratal.eval.caption_compare.compare_captions`.

1. Take the accepted rows of a refine version that have a refined caption and whose image has
   a CLIP vector (the ``label`` stage stored it; a report never computes one).
2. Encode both captions with CLIP's text tower on the CPU, each distinct text once, cached by
   the text. Both sides go through the same encoder: the row's ``clip_score`` was measured on
   the GPU in fp16 and is not compared with a score measured here.
3. Score each pair with the label stage's own :func:`~stratal.label.scoring.clip_similarity`,
   and hand both lists of scores to the owner's statistics.

Bounded by the accepted rows: their captions, two scores each and one packed text vector
(1 KB) per distinct caption. Image vectors are held a batch at a time.
"""

import dataclasses
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Protocol

from pydantic import BaseModel, ConfigDict, Field

from stratal.core.errors import NoImageEmbeddings, StratalError
from stratal.eval import report_stats
from stratal.eval.caption_compare import TIE, CaptionComparison
from stratal.label.models import Vector
from stratal.label.refining import caption_key
from stratal.label.scoring import clip_similarity
from stratal.label.semantic import pack_vector, unpack_vector
from stratal.mon.sink import EventSink
from stratal.pretrained.catalog import get_model
from stratal.storage.derivations import KIND_CLIP_TEXT, DerivationCache, params_hash
from stratal.storage.manifest import STATUS_ACCEPTED, iter_rows

KIND = "caption_compare"
STAGE = "caption_compare"
STAGE_COMPARED = "refine"
ALGORITHM_VERSION = 1
EDGES: tuple[float, ...] = tuple(round(i * 0.015, 3) for i in range(35))
"""0.000 to 0.510 in steps of 0.015, fixed, so two reports compare bin by bin."""
_TEXT_BATCH = 64
_PAIR_BATCH = 500
_LOOKUP_BATCH = 1000
_COLUMNS = [
    "row_key",
    "status",
    "sha256",
    "derived_sha256",
    "caption",
    "refined_caption",
    "refine_model",
    "refine_model_revision",
]


class CaptionCompareConfig(BaseModel):
    """Settings for the caption comparison (LABEL-1.7)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    kind: Literal["caption_compare"] = KIND
    clip_model: Literal["clip-vit-b-32-laion2b"] = "clip-vit-b-32-laion2b"
    confidence: float = Field(default=0.95, gt=0, lt=1, description="Of the interval.")
    largest: int = Field(
        default=10, ge=1, le=100, description="Most improved and most worsened rows listed."
    )


class TextEncoder(Protocol):
    @property
    def version(self) -> str:
        """Of the libraries: it is in the cache key."""
        ...

    def embed_many(self, texts: Sequence[str]) -> list[Vector]: ...


class Compare(Protocol):
    def __call__(
        self, raw: Sequence[float], refined: Sequence[float], *, confidence: float = ...
    ) -> CaptionComparison: ...


ImageVectors = Callable[[Sequence[str]], Mapping[str, Vector]]
"""The stored CLIP vectors of preprocessed images, by their hash."""


@dataclass(frozen=True)
class _Pair:
    row_key: str
    sha256: str
    derived_sha256: str
    raw: str
    refined: str


def text_params(config: CaptionCompareConfig, encoder: TextEncoder) -> dict[str, Any]:
    """What can change a caption's vector, besides the caption itself."""
    model = get_model(config.clip_model)
    return {
        "kind": KIND_CLIP_TEXT,
        "model": model.name,
        "revision": model.revision,
        "device": "cpu",
        "dtype": "fp32",
        "library": encoder.version,
        "stored": "float16",
    }


def _encode(
    texts: Sequence[str],
    *,
    open_encoder: Callable[[], TextEncoder],
    config: CaptionCompareConfig,
    cache: DerivationCache,
    sink: EventSink,
    checkpoint: Callable[[], None],
) -> tuple[dict[str, str], int]:
    """Each distinct text's packed vector by its key, and how many came from the cache."""
    encoder = open_encoder()
    params = params_hash(text_params(config, encoder))
    by_key = {caption_key(text): text for text in texts}
    keys = sorted(by_key)
    found: dict[str, str] = {}
    for batch in _chunks(keys, _LOOKUP_BATCH):
        hits = cache.get_many(KIND_CLIP_TEXT, params, batch)
        found.update({key: str(value) for key, value in hits.items()})
    cached = len(found)
    todo = [key for key in keys if key not in found]
    sink.emit(
        stage=STAGE,
        message=f"Encoding {len(todo):,} of {len(keys):,} distinct captions on the CPU "
        f"({cached:,} from the cache)",
        metrics={"texts": len(keys), "text_cache_hits": cached},
    )
    done = 0
    for batch in _chunks(todo, _TEXT_BATCH):
        checkpoint()
        vectors = encoder.embed_many([by_key[key] for key in batch])
        values = {key: pack_vector(v) for key, v in zip(batch, vectors, strict=True)}
        cache.put_many(KIND_CLIP_TEXT, params, values)
        found.update(values)
        done += len(batch)
        sink.emit(
            stage=STAGE,
            message=f"Encoded {done:,} of {len(todo):,} captions",
            step=done,
            total=len(todo),
        )
    return found, cached


def _rows(manifest: Path) -> tuple[list[_Pair], int, dict[str, str]]:
    """The accepted rows with both captions, how many lack a refined one, and what refined."""
    pairs: list[_Pair] = []
    not_refined = 0
    refiner: dict[str, str] = {}
    for row in iter_rows(manifest, columns=_COLUMNS):
        if row["status"] != STATUS_ACCEPTED:
            continue
        if not row.get("refined_caption"):
            not_refined += 1
            continue
        refiner = {
            "model": str(row["refine_model"]),
            "revision": str(row["refine_model_revision"]),
        }
        pairs.append(
            _Pair(
                str(row["row_key"]),
                str(row["sha256"]),
                str(row["derived_sha256"] or ""),
                str(row["caption"]),
                str(row["refined_caption"]),
            )
        )
    return pairs, not_refined, refiner


def _chunks[T](items: Sequence[T], size: int) -> Iterator[Sequence[T]]:
    for start in range(0, len(items), size):
        yield items[start : start + size]


def assemble_caption_report(
    *,
    manifest: Path,
    version_id: str,
    config: CaptionCompareConfig,
    compare: Compare,
    open_encoder: Callable[[], TextEncoder],
    image_vectors: ImageVectors,
    cache: DerivationCache,
    sink: EventSink,
    checkpoint: Callable[[], None] = lambda: None,
) -> dict[str, Any]:
    """The comparison of one refine version, as a JSON-ready dict (LABEL-1.7.AC1)."""
    started = time.monotonic()
    refined, not_refined, refiner = _rows(manifest)
    if not refined:
        raise StratalError(
            f"{version_id} has no accepted row with a refined caption to compare.",
            suggested_action="Compare a version made by the refine stage.",
        )
    with_vector: set[str] = set()
    for batch in _chunks(sorted({p.derived_sha256 for p in refined} - {""}), _LOOKUP_BATCH):
        with_vector.update(image_vectors(batch))
    pairs = [p for p in refined if p.derived_sha256 in with_vector]
    if len(pairs) < 2:
        raise NoImageEmbeddings(
            f"{len(pairs)} of {len(refined):,} refined rows of {version_id} have a CLIP image "
            "vector; a comparison needs at least 2.",
            suggested_action="Run the label stage on these images, then refine again: the label "
            "stage computes the vectors, a report never does.",
        )
    texts, cached = _encode(
        [text for p in pairs for text in (p.raw, p.refined)],
        open_encoder=open_encoder,
        config=config,
        cache=cache,
        sink=sink,
        checkpoint=checkpoint,
    )
    raw_scores: list[float] = []
    refined_scores: list[float] = []
    for batch in _chunks(pairs, _PAIR_BATCH):
        checkpoint()
        stored = image_vectors([p.derived_sha256 for p in batch])
        images = [stored[p.derived_sha256] for p in batch]
        raw_scores += clip_similarity(
            images, [unpack_vector(texts[caption_key(p.raw)]) for p in batch]
        )
        refined_scores += clip_similarity(
            images, [unpack_vector(texts[caption_key(p.refined)]) for p in batch]
        )
    comparison = compare(raw_scores, refined_scores, confidence=config.confidence)
    clip = get_model(config.clip_model)
    return {
        "kind": KIND,
        "version_id": version_id,
        "algorithm_version": ALGORITHM_VERSION,
        "clip": {
            "model": clip.name,
            "revision": clip.revision,
            "display": clip.display,
            "device": "cpu",
        },
        "refine": {**refiner, "display": get_model(refiner["model"]).display},
        "rows": {
            "accepted": len(refined) + not_refined,
            "compared": len(pairs),
            "not_refined": not_refined,
            "no_vector": len(refined) - len(pairs),
        },
        "comparison": dataclasses.asdict(comparison),
        "distributions": {
            "raw": dataclasses.asdict(report_stats.score_distribution(raw_scores, edges=EDGES)),
            "refined": dataclasses.asdict(
                report_stats.score_distribution(refined_scores, edges=EDGES)
            ),
        },
        "largest": _largest(pairs, raw_scores, refined_scores, config.largest),
        "texts": {"distinct": len(texts), "from_cache": cached},
        "seconds": round(time.monotonic() - started, 1),
    }


def _largest(
    pairs: Sequence[_Pair], raw: Sequence[float], refined: Sequence[float], count: int
) -> dict[str, list[dict[str, Any]]]:
    """The rows whose score changed most, each way. Equal scores (within a tie) are neither."""
    rows: list[dict[str, Any]] = [
        {
            "row_key": p.row_key,
            "sha256": p.sha256,
            "derived_sha256": p.derived_sha256,
            "caption": p.raw,
            "refined_caption": p.refined,
            "raw": a,
            "refined": b,
            "difference": b - a,
        }
        for p, a, b in zip(pairs, raw, refined, strict=True)
    ]
    up = sorted(
        (r for r in rows if r["difference"] > TIE), key=lambda r: (-r["difference"], r["row_key"])
    )
    down = sorted(
        (r for r in rows if r["difference"] < -TIE), key=lambda r: (r["difference"], r["row_key"])
    )
    return {"improved": up[:count], "worsened": down[:count]}
