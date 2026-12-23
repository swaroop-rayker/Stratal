# pyright: basic, reportMissingImports=false
# PyTorch is installed only in the GPU image.
"""Test only (E-039): ask a translation report to pause, as the heat guard does.

With ``STRATAL_TEST_COMPARE_PAUSE=<marker file>`` set and this module named in
``STRATAL_EXTRA_STAGES``, the first report to reach its second system, and only while the
marker file does not exist yet, asks for a pause the way the API and the heat guard do,
waits until the stage's stop flag will have read it, and then translates as usual. The
marker makes the resumed report run through; the first system is then reused, not
translated again. Everything after the request is the
production path.
"""

import os
import time
from pathlib import Path
from typing import Any

from sqlalchemy.orm import Session

from stratal.core.bus import Bus
from stratal.core.settings import get_settings
from stratal.db.engine import get_engine
from stratal.runtime import jobs as job_service
from stratal.translate import compare_stage

PAUSE_ENV = "STRATAL_TEST_COMPARE_PAUSE"
_real = compare_stage.marian_translate


def _pausing(run: Any, config: Any) -> Any:
    translate = _real(run, config)
    calls = [0]

    def second(sources: list[str], adapter: Path | None, progress: Any) -> Any:
        calls[0] += 1
        marker = os.environ.get(PAUSE_ENV, "")
        if calls[0] == 2 and marker and __name__ in os.environ.get("STRATAL_EXTRA_STAGES", ""):
            path = Path(marker)
            if not path.exists():
                path.write_text(run.ctx.job_id)
                with Session(get_engine()) as session, session.begin():
                    job_service.request_pause(session, run.ctx.job_id)
                Bus(get_settings().redis_url, timeout_s=1.0).set_control(run.ctx.job_id, "pause")
                time.sleep(0.6)
        return translate(sources, adapter, progress)

    return second


compare_stage.marian_translate = _pausing
