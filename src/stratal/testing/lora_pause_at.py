# pyright: basic, reportMissingImports=false
# PyTorch is installed only in the GPU image.
"""Test only (IMG-1.2, E-037): pause a LoRA run exactly at a chosen step.

A pause from ``POST /pause`` lands wherever the run happens to be, so a test cannot aim it
at a validation step. The stage's process imports this module through
``STRATAL_EXTRA_STAGES``; with ``STRATAL_TEST_LORA_PAUSE_AT=<job_id>:<step>`` set, it wraps
the stage's ``train_lora_steps`` so that the call which reaches that step asks for a pause
the way the API does (``request_pause`` in PostgreSQL, the control flag in Redis), waits
until the stage's stop flag will have read it (it reads Redis at most twice a second), and
reports the call as stopped. Everything after that is the production path.
"""

import dataclasses
import os
import time
from typing import Any

from sqlalchemy.orm import Session

from stratal.core.bus import Bus
from stratal.core.settings import get_settings
from stratal.db.engine import get_engine
from stratal.image import lora_stage
from stratal.runtime import jobs as job_service

PAUSE_AT_ENV = "STRATAL_TEST_LORA_PAUSE_AT"
_real = lora_stage.train_lora_steps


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


lora_stage.train_lora_steps = _pause_at
