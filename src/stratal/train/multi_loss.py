# pyright: basic, reportMissingImports=false
# PyTorch exists only in the GPU and ML images.
"""Multi-output weighted loss, per-output metrics, and image-caption training dataset
(BUILD-2.5.AC1, BUILD-2.9, ADR-0029 §5).
"""

import math
import re
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import Dataset

from stratal.build.spec_v2 import GraphSpecV2, OutputSpec
from stratal.train.data import to_tensor

_WORD_RE = re.compile(r"[a-z0-9]+|[^\s\w]")

PAD_ID = 0
UNK_ID = 1
BOS_ID = 2
EOS_ID = 3


class CaptionVocab:
    """Deterministic word-level tokenizer fitted on train-split captions (zero downloads)."""

    def __init__(self, stoi: dict[str, int], *, max_vocab: int) -> None:
        self.stoi = stoi
        self.size = max(max_vocab, len(stoi))

    @classmethod
    def fit(cls, captions: Iterable[str], *, max_vocab: int = 16_000) -> "CaptionVocab":
        counts: Counter[str] = Counter()
        for cap in captions:
            counts.update(_WORD_RE.findall(cap.lower()))
        stoi: dict[str, int] = {"<pad>": PAD_ID, "<unk>": UNK_ID, "<bos>": BOS_ID, "<eos>": EOS_ID}
        limit = max(4, max_vocab)
        for token, _ in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])):
            if len(stoi) >= limit:
                break
            if token not in stoi:
                stoi[token] = len(stoi)
        return cls(stoi, max_vocab=limit)

    def encode(self, text: str, *, max_len: int) -> list[int]:
        tokens = _WORD_RE.findall(text.lower())
        ids = [BOS_ID]
        for tok in tokens[: max(0, max_len - 2)]:
            ids.append(self.stoi.get(tok, UNK_ID))
        if len(ids) < max_len:
            ids.append(EOS_ID)
        if len(ids) < max_len:
            ids.extend([PAD_ID] * (max_len - len(ids)))
        return ids[:max_len]

    def to_json(self) -> dict[str, Any]:
        return {"kind": "word", "size": self.size, "stoi": self.stoi}


class ClipCaptionTokenizer:
    """Offline wrapper around already-pulled CLIP B/32 tokenizer (zero downloads)."""

    def __init__(self, tokenizer: Any, *, vocab_limit: int) -> None:
        self._tok = tokenizer
        self.size = vocab_limit

    @classmethod
    def try_load(cls, data_dir: Path, *, vocab_limit: int) -> "ClipCaptionTokenizer | None":
        from stratal.pretrained.catalog import local_path
        from stratal.pretrained.status import models_dir

        try:
            path = local_path(models_dir(data_dir), "clip-vit-b-32-laion2b")
        except Exception:
            return None
        try:
            from transformers import CLIPTokenizerFast

            tok = CLIPTokenizerFast.from_pretrained(str(path), local_files_only=True)
            if int(tok.vocab_size) > vocab_limit:
                return None
            return cls(tok, vocab_limit=vocab_limit)
        except Exception:
            return None

    def encode(self, text: str, *, max_len: int) -> list[int]:
        out = self._tok(
            text,
            truncation=True,
            max_length=max_len,
            padding="max_length",
            return_attention_mask=False,
        )
        return [int(i) % self.size for i in out["input_ids"][:max_len]]


class ImageCaptionDataset(Dataset):
    """Multi-input dataset for ``image_caption`` splits (ADR-0029 rule 17).

    Resizes images on the fly to ``image_size`` ``(H, W)`` and tokenizes captions to
    fixed ``max_len``. Yields ``(inputs_dict, targets_dict)``.
    """

    def __init__(
        self,
        items: Sequence[tuple[Path, str]],
        *,
        image_size: tuple[int, int] = (64, 64),
        max_len: int = 48,
        vocab: CaptionVocab | ClipCaptionTokenizer,
        image_key: str = "image",
        caption_key: str = "caption",
    ) -> None:
        self.items = list(items)
        self.image_size = image_size  # (H, W)
        self.max_len = max_len
        self.vocab = vocab
        self.image_key = image_key
        self.caption_key = caption_key

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, index: int) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
        path, caption = self.items[index]
        h, w = self.image_size
        with Image.open(path) as img:
            resized = img.convert("RGB").resize((w, h), Image.Resampling.BILINEAR)
            img_t = to_tensor(resized)
        tok_t = torch.tensor(self.vocab.encode(caption, max_len=self.max_len), dtype=torch.long)
        inputs = {self.image_key: img_t, self.caption_key: tok_t}
        targets = {"caption": tok_t, "pair": torch.tensor(index, dtype=torch.long)}
        return inputs, targets


class MarianPairTokenizer:
    """Thin wrapper over a locally pulled MarianMT tokenizer; never downloads (NFR-7)."""

    def __init__(self, tok: Any, *, vocab_limit: int) -> None:
        self._tok = tok
        self.vocab_size = vocab_limit

    @classmethod
    def try_load(
        cls,
        data_dir: Path,
        languages: tuple[str, str] | None,
        *,
        vocab_limit: int,
    ) -> "MarianPairTokenizer | None":
        if languages is None:
            return None
        try:
            from transformers import AutoTokenizer  # type: ignore[import-untyped]

            from stratal.pretrained.catalog import local_path
            from stratal.pretrained.status import models_dir
            from stratal.translate.pairs import DIRECTIONS

            found = DIRECTIONS.get(languages)
            if found is None:
                return None
            folder = local_path(models_dir(data_dir), found.model)
            if not folder.is_dir():
                return None
            tok = AutoTokenizer.from_pretrained(str(folder), local_files_only=True)
            return cls(tok, vocab_limit=vocab_limit)
        except Exception:
            return None

    def encode(self, text: str, *, max_len: int) -> list[int]:
        ids: list[int] = list(
            self._tok.encode(text, truncation=True, max_length=max_len, add_special_tokens=True)
        )
        ids = [i if 0 <= i < self.vocab_size else UNK_ID for i in ids]
        if len(ids) < max_len:
            ids.extend([PAD_ID] * (max_len - len(ids)))
        return ids[:max_len]


class ParallelTextDataset(Dataset[tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]]):
    """Multi-input dataset for ``parallel_text`` splits (ADR-0029 Addendum A).

    Tokenizes ``(source, target)`` sentence pairs with a locally pulled MarianMT
    tokenizer or a train-split word vocabulary fallback.
    """

    def __init__(
        self,
        items: Sequence[tuple[str, str]],
        *,
        src_max_len: int = 128,
        tgt_max_len: int = 128,
        vocab: CaptionVocab | MarianPairTokenizer,
        src_key: str = "source",
        tgt_key: str = "target",
    ) -> None:
        self.items = list(items)
        self.src_max_len = src_max_len
        self.tgt_max_len = tgt_max_len
        self.vocab = vocab
        self.src_key = src_key
        self.tgt_key = tgt_key

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, index: int) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
        src_text, tgt_text = self.items[index]
        src_t = torch.tensor(
            self.vocab.encode(src_text, max_len=self.src_max_len), dtype=torch.long
        )
        tgt_t = torch.tensor(
            self.vocab.encode(tgt_text, max_len=self.tgt_max_len), dtype=torch.long
        )
        inputs = {self.src_key: src_t, self.tgt_key: tgt_t}
        targets = {"target": tgt_t, self.tgt_key: tgt_t}
        return inputs, targets


@dataclass
class MultiLossResult:
    total: torch.Tensor
    per_output: dict[str, torch.Tensor]
    aux_loss: torch.Tensor | None
    metrics: dict[str, float]


def _single_output_loss(
    out_spec: OutputSpec, pred: torch.Tensor, target: torch.Tensor | None
) -> torch.Tensor:
    kind = out_spec.loss
    if kind == "none":
        return pred.sum() * 0.0
    if kind == "contrastive":
        # Symmetric InfoNCE over (B, B) similarity logits
        bsz = pred.shape[0]
        labels = torch.arange(bsz, device=pred.device, dtype=torch.long)
        return 0.5 * (F.cross_entropy(pred, labels) + F.cross_entropy(pred.T, labels))
    if target is None:
        raise ValueError(f"missing target '{out_spec.target}' for loss '{kind}'")
    if kind == "cross_entropy":
        return F.cross_entropy(pred, target.long())
    if kind == "next_token":
        # Shifted next-token cross-entropy: pred (B, L, V), target (B, L)
        if pred.ndim != 3:
            raise ValueError(f"next_token expects 3-D logits (B, L, V), got {tuple(pred.shape)}")
        logits = pred[:, :-1, :].reshape(-1, pred.shape[-1])
        labels = target[:, 1:].long().reshape(-1)
        if (labels != PAD_ID).any():
            return F.cross_entropy(logits, labels, ignore_index=PAD_ID)
        return F.cross_entropy(logits, labels)
    # Regression / binary losses
    p = pred.squeeze(-1) if pred.ndim > target.ndim else pred
    t = target.float()
    if kind == "mse":
        return F.mse_loss(p, t)
    if kind == "l1":
        return F.l1_loss(p, t)
    if kind == "huber":
        return F.huber_loss(p, t)
    if kind == "bce":
        return F.binary_cross_entropy_with_logits(p, t)
    raise ValueError(f"unsupported loss kind {kind!r}")


@torch.no_grad()
def _single_output_metric(
    out_spec: OutputSpec,
    pred: torch.Tensor,
    target: torch.Tensor | None,
    loss_tensor: torch.Tensor,
) -> float | None:
    metric = out_spec.metric
    if metric == "none":
        return None
    if metric == "perplexity":
        return math.exp(min(float(loss_tensor.detach()), 20.0))
    if metric == "recall_at_5":
        bsz = pred.shape[0]
        if bsz == 0 or pred.ndim != 2:
            return 0.0
        k = min(5, pred.shape[1])
        topk = pred.topk(k, dim=-1).indices
        labels = torch.arange(bsz, device=pred.device).unsqueeze(1)
        return float((topk == labels).any(dim=1).float().mean().item())
    if target is None:
        return None
    if metric == "accuracy":
        return float((pred.argmax(dim=-1) == target.long()).float().mean().item())
    p = pred.squeeze(-1) if pred.ndim > target.ndim else pred
    t = target.float()
    if metric == "rmse":
        return math.sqrt(max(float(F.mse_loss(p, t).item()), 0.0))
    if metric == "mae":
        return float(F.l1_loss(p, t).item())
    return None


def compute_multi_loss(
    spec: GraphSpecV2,
    outputs: Mapping[str, torch.Tensor],
    targets: Mapping[str, torch.Tensor],
    *,
    aux_loss: torch.Tensor | None = None,
) -> MultiLossResult:
    """Compute ``sum(w_i * L_i) + aux_loss`` and per-output losses/metrics (BUILD-2.9)."""
    per_output: dict[str, torch.Tensor] = {}
    metrics_out: dict[str, float] = {}
    weighted_terms: list[torch.Tensor] = []

    for name, out_spec in spec.outputs.items():
        pred = outputs[name]
        tgt = targets.get(out_spec.target)
        if tgt is None and len(targets) == 1:
            tgt = next(iter(targets.values()))
        loss_i = _single_output_loss(out_spec, pred, tgt)
        per_output[name] = loss_i
        if out_spec.loss != "none":
            weighted_terms.append(loss_i * float(out_spec.weight))
        mval = _single_output_metric(out_spec, pred, tgt, loss_i)
        if mval is not None:
            metrics_out[f"{out_spec.metric}_{name}"] = mval

    if weighted_terms:
        total = weighted_terms[0]
        for term in weighted_terms[1:]:
            total = total + term
    else:
        first = next(iter(outputs.values()))
        total = first.sum() * 0.0

    if aux_loss is not None:
        total = total + aux_loss

    return MultiLossResult(
        total=total,
        per_output=per_output,
        aux_loss=aux_loss,
        metrics=metrics_out,
    )
