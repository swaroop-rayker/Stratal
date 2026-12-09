# pyright: basic, reportMissingImports=false
# PyTorch is installed only in the GPU image.
"""Test only (IMG-1.2): the ``lora`` stage runs out of GPU memory for real at its first
training step.

A LoRA request cannot ask for more than the card holds (batch at most 4, 512 px), and on
this laptop an overflow of the card itself spills into shared memory instead of failing, so
only PyTorch's own cap can be made to refuse. The stage's process imports this module
through ``STRATAL_EXTRA_STAGES``. It wraps the stage's ``train_lora_steps`` so that, just
before each training call, the cap is lowered to what the process already holds plus 1 MiB.
The step's activations cannot fit, and the allocator raises a genuine
``torch.OutOfMemoryError``. Everything after that is the production path: the owner's
:class:`~stratal.image.lora_state.LoraOutOfMemory`, the stage's ``GpuOom``, the job's
failure.

Nothing changes unless this module is named in ``STRATAL_EXTRA_STAGES`` when the stage
runs, so importing it in the test process is harmless.
"""

import os
from typing import Any

from stratal.image import lora_stage

_real = lora_stage.train_lora_steps


def _squeezed(opened: Any, *args: Any, **kwargs: Any) -> Any:
    if __name__ in os.environ.get("STRATAL_EXTRA_STAGES", ""):
        import torch

        torch.cuda.empty_cache()
        total = torch.cuda.get_device_properties(0).total_memory
        torch.cuda.set_per_process_memory_fraction((torch.cuda.memory_reserved() + 2**20) / total)
    return _real(opened, *args, **kwargs)


lora_stage.train_lora_steps = _squeezed
