# pyright: basic, reportMissingImports=false
# PyTorch is installed only in the GPU image.
"""Test only (TRANS-1.2): pause a seq2seq run exactly at a chosen step, as
:mod:`stratal.testing.lora_pause_at` does for the image LoRA.

With ``STRATAL_TEST_SEQ2SEQ_PAUSE_AT=<job_id>:<step>`` set and this module named in
``STRATAL_EXTRA_STAGES``, the training call that reaches that step asks for a pause the way
the API does, waits until the stage's stop flag will have read it, and reports the call as
stopped. Everything after that is the production path.
"""

import dataclasses
import os
import time
from typing import Any

from sqlalchemy.orm import Session

from stratal.core.bus import Bus
from stratal.core.settings import get_settings
from stratal.db.engine import get_engine
from stratal.runtime import jobs as job_service
from stratal.translate import seq2seq_stage

PAUSE_AT_ENV = "STRATAL_TEST_SEQ2SEQ_PAUSE_AT"
_real = seq2seq_stage.train_seq2seq_lora_steps


def _pause_at(*args: Any, **kwargs: Any) -> Any:
    done = _real(*args, **kwargs)
    spec = os.environ.get(PAUSE_AT_ENV, "")
    if ":" not in spec or __name__ not in os.environ.get("STRATAL_EXTRA_STAGES", ""):
        return done
    job_id, step = spec.rsplit(":", 1)
    if done.next_step != int(step) or done.stopped:
        return done
    with Session(get_engine()) as session, session.begin():
        job_service.request_pause(session, job_id)
    Bus(get_settings().redis_url, timeout_s=1.0).set_control(job_id, "pause")
    time.sleep(0.6)
    return dataclasses.replace(done, stopped=True)


seq2seq_stage.train_seq2seq_lora_steps = _pause_at
