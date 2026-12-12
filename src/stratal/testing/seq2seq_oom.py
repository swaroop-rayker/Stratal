# pyright: basic, reportMissingImports=false
# PyTorch is installed only in the GPU image.
"""Test only (TRANS-1.2): the ``seq2seq`` stage runs out of GPU memory for real at its first
training step, as :mod:`stratal.testing.lora_oom` does for the image LoRA.

On this laptop an overflow of the card spills into shared memory instead of failing, so only
PyTorch's own cap can be made to refuse. Named in ``STRATAL_EXTRA_STAGES``, this module lowers
the cap to what the process holds plus 1 MiB just before the training call; the step's
activations cannot fit and the allocator raises a genuine ``torch.OutOfMemoryError``. The
owner's :class:`~stratal.translate.seq2seq_train.Seq2SeqOutOfMemory`, the stage's ``GpuOom``
and the job's failure follow on the production path.
"""

import os
from typing import Any

from stratal.translate import seq2seq_stage

_real = seq2seq_stage.train_seq2seq_lora_steps


def _squeezed(*args: Any, **kwargs: Any) -> Any:
    if __name__ in os.environ.get("STRATAL_EXTRA_STAGES", ""):
        import torch

        torch.cuda.empty_cache()
        total = torch.cuda.get_device_properties(0).total_memory
        torch.cuda.set_per_process_memory_fraction((torch.cuda.memory_reserved() + 2**20) / total)
    return _real(*args, **kwargs)


seq2seq_stage.train_seq2seq_lora_steps = _squeezed
