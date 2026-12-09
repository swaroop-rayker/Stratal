# pyright: basic, reportMissingImports=false
# PyTorch is installed only in the worker images.
"""IMG-1.4 (ADR-0027 rules 12 and 13): the import's tensor and smoke refusals. A weights file
that is not safetensors, a tensor of another type or holding NaN, and a test image of one
flat colour are each refused with their reason. (``shape_mismatch`` is refused on the card in
``test_IMG_1_4_round_trip``.)"""

import pickle
from pathlib import Path
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from stratal.bundles import checks, import_stage  # noqa: E402
from stratal.bundles.checks import Refused  # noqa: E402

pytestmark = pytest.mark.torch


def test_IMG_1_4_not_safetensors_is_refused(tmp_path: Path) -> None:
    fake = tmp_path / "adapter_model.safetensors"
    fake.write_bytes(pickle.dumps({"w": [1, 2, 3]}))
    with pytest.raises(Refused) as error:
        checks.read_weights(fake)
    assert error.value.reason == "not_safetensors"


def test_IMG_1_4_bad_values_are_refused() -> None:
    checks.check_values({"a": torch.zeros(2, 2), "b": torch.ones(2, dtype=torch.float16)})
    with pytest.raises(Refused, match="NaN or Inf") as error:
        checks.check_values({"a": torch.tensor([1.0, float("nan")])})
    assert error.value.reason == "bad_values"
    with pytest.raises(Refused, match="not fp32 or fp16"):
        checks.check_values({"a": torch.zeros(2, dtype=torch.int64)})


def test_IMG_1_4_a_flat_or_failing_smoke_image_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from PIL import Image

    from stratal.image import generate_stage

    class Pipe:
        def __init__(self, image: object) -> None:
            self.image = image

        def __call__(self, *args: object, **kwargs: object) -> object:
            if isinstance(self.image, Exception):
                raise self.image
            return SimpleNamespace(images=[self.image])

    monkeypatch.setattr(
        torch, "Generator", lambda *a, **k: SimpleNamespace(manual_seed=lambda s: None)
    )
    flat = Image.new("RGB", (8, 8), "grey")
    monkeypatch.setattr(generate_stage, "load_pipeline", lambda *a: Pipe(flat))
    with pytest.raises(Refused, match="one flat colour") as error:
        import_stage._smoke(tmp_path, tmp_path, "a cat")
    assert error.value.reason == "smoke_failed"
    monkeypatch.setattr(generate_stage, "load_pipeline", lambda *a: Pipe(RuntimeError("boom")))
    with pytest.raises(Refused, match="could not be made"):
        import_stage._smoke(tmp_path, tmp_path, "a cat")
    noisy = Image.effect_noise((8, 8), 64).convert("RGB")
    monkeypatch.setattr(generate_stage, "load_pipeline", lambda *a: Pipe(noisy))
    _, image, _ = import_stage._smoke(tmp_path, tmp_path, "a cat")
    assert image is noisy
