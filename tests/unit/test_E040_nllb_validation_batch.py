"""E-040: NLLB's first validation ran out of memory at 16 pairs a batch (job_0335); each
family now validates at most at its largest training batch."""

import pytest

pytest.importorskip("torch")

from stratal.translate.seq2seq_config import FAMILIES
from stratal.translate.seq2seq_stage import EVAL_BATCH, eval_batch

pytestmark = [pytest.mark.torch]


def test_E040_nllb_validates_at_its_training_batch() -> None:
    assert eval_batch(FAMILIES["nllb"]) == 4
    assert eval_batch(FAMILIES["marian"]) == EVAL_BATCH == 16  # unchanged for MarianMT
