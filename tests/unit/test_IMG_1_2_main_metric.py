"""IMG-1.2 on SCR-11 (M14-sheets_v1 frame F): an image LoRA's main metric is its validation
loss, named so the page says "val loss"; a classifier keeps its validation accuracy."""

from stratal.db.models import ModelVersion
from stratal.registry.store import _metric_of  # pyright: ignore[reportPrivateUsage]


def test_IMG_1_2_an_adapter_without_accuracy_shows_its_validation_loss() -> None:
    lora = ModelVersion(
        weights_kind="adapter", metrics={"val_loss": 0.1079, "base_val_loss": 0.1162}
    )
    assert _metric_of(lora) == ("val_loss", 0.1079)


def test_IMG_1_2_accuracy_stays_the_main_metric_when_there_is_one() -> None:
    net = ModelVersion(weights_kind="full", metrics={"val_accuracy": 0.84, "val_loss": 0.5})
    assert _metric_of(net) == ("val_accuracy", 0.84)
    full = ModelVersion(weights_kind="full", metrics={"val_loss": 0.5})
    assert _metric_of(full) == (None, None), "only an adapter falls back to its loss"
    assert _metric_of(ModelVersion(weights_kind="adapter", metrics=None)) == (None, None)
