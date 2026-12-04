# pyright: basic, reportMissingImports=false
# PyTorch and diffusers are installed only in the GPU image.
"""IMG-1.1 end to end (ADR-0026 rules 1 to 7, 26; OC-22): ``POST /generations`` runs the
``generate`` job on the card, writes the PNGs, records them in the row, serves them, and
the same seed gives the same bytes.

The "pulled" SD 1.5 is a tiny pipeline built from configs with random weights (a UNet,
VAE and text encoder a few MB each), saved where ``models pull`` would put ``sd-1.5`` as
an ``fp16`` variant, with the real pulled tokenizer and scheduler config, so nothing is
downloaded. The images are noise; what is checked is everything around them. Skipped
when ``sd-1.5`` is not pulled.

Markers ``integration`` and ``torch``: run in the GPU image with the stack up.
"""

import hashlib
import shutil
from collections.abc import Iterator
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from sqlalchemy.orm import Session  # noqa: E402

from stratal.core.settings import get_settings  # noqa: E402
from stratal.db.engine import get_engine  # noqa: E402
from stratal.db.models import Generation  # noqa: E402
from stratal.pretrained.catalog import STAMP, get_model, model_dir  # noqa: E402
from stratal.pretrained.status import models_dir  # noqa: E402
from stratal.testing.harness import Runner  # noqa: E402
from stratal.testing.pipeline import PipelineApi  # noqa: E402
from stratal.testing.tiny_sd import save_tiny_sd  # noqa: E402

pytestmark = [pytest.mark.integration, pytest.mark.torch]

PULLED = Path("/data/models/sd-1.5")


@pytest.fixture
def tiny_sd() -> Iterator[Path]:
    model = get_model("sd-1.5")
    real = PULLED / model.revision
    if not (real / STAMP).is_file():
        pytest.skip("sd-1.5 is not pulled; its tokenizer is needed")
    folder = save_tiny_sd(model_dir(models_dir(get_settings().data_dir), model), real)
    yield folder
    shutil.rmtree(folder, ignore_errors=True)


def _generate(api: PipelineApi, runner: Runner, **fields: object) -> dict:
    response = api.client.post(
        "/api/v1/generations", json={"prompt": "a red bus", "steps": 10, **fields}
    )
    assert response.status_code == 202, response.text
    runner.queue.extend(api.queued)
    api.queued.clear()
    runner.run_queued()
    runner.collect()
    body = response.json()
    job = runner.job(body["job"]["id"])
    assert job["state"] == "completed", job
    return api.client.get(f"/api/v1/generations/{body['generation']['id']}").json()


def test_IMG_1_1_a_generation_writes_records_and_serves_its_images(
    runner: Runner, tiny_sd: Path
) -> None:
    del tiny_sd
    api = PipelineApi(runner)
    generation = _generate(api, runner, images=2, seed=21)
    assert generation["job_state"] == "completed"
    assert [(f["n"], f["seed"]) for f in generation["files"]] == [(0, 21), (1, 22)]
    assert generation["seconds"] and generation["peak_vram_reserved_mb"]
    assert generation["load_s"] is not None
    data = get_settings().data_dir
    for entry in generation["files"]:
        image = api.client.get(entry["url"])
        assert image.status_code == 200 and image.headers["content-type"] == "image/png"
        assert hashlib.sha256(image.content).hexdigest() == entry["sha256"]
        assert image.content[:8] == b"\x89PNG\r\n\x1a\n"
    with Session(get_engine()) as session:
        row = session.get(Generation, generation["id"])
        assert row is not None and row.files is not None
        assert (data / str(row.files[0]["path"])).is_file()
    events = [e["message"] for e in runner.events(generation["job_id"])]
    assert any("step 10 of 10" in m for m in events), events
    assert any(m.startswith("Saved 2 image(s)") for m in events), events


def test_IMG_1_1_the_same_seed_gives_the_same_image(runner: Runner, tiny_sd: Path) -> None:
    del tiny_sd
    api = PipelineApi(runner)
    first = _generate(api, runner, seed=5)
    second = _generate(api, runner, seed=5)
    other = _generate(api, runner, seed=6)
    assert first["files"][0]["sha256"] == second["files"][0]["sha256"]  # OC-22
    assert first["files"][0]["sha256"] != other["files"][0]["sha256"]
