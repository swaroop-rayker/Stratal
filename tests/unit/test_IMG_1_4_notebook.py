"""IMG-1.4.AC2 (ADR-0027 Addendum A1): a bundle's Colab notebook. Valid nbformat 4 asking for a
T4; the bundle's ID and hash in its cells; the bundle's own scan (rule 7) finds nothing; every
code cell is valid Python once IPython's ``!`` lines are set aside; the training is ``run.py``.
"""

import ast
import json
from typing import Any

from stratal.bundles.notebook import make_notebook, notebook_problems, render

BUNDLE = "rr_f6a2f96a0761"
SHA = "3b80a59ce0d0d9182ea64d501d8709c08e0fea65eb76d0cc854673ab92383342"


def _notebook() -> dict[str, Any]:
    loaded: dict[str, Any] = json.loads(
        render(
            make_notebook(
                bundle_id=BUNDLE, sha256=SHA, dataset="coco1k", rank=8, drop_folder=".\\imports"
            )
        )
    )
    return loaded


def _code(notebook: dict[str, Any]) -> list[str]:
    cells: list[dict[str, Any]] = notebook["cells"]
    return ["".join(c["source"]) for c in cells if c["cell_type"] == "code"]


def test_IMG_1_4_notebook_is_nbformat_4_and_asks_for_a_t4() -> None:
    notebook = _notebook()
    assert notebook["nbformat"] == 4 and isinstance(notebook["nbformat_minor"], int)
    assert notebook["metadata"]["accelerator"] == "GPU"
    assert notebook["metadata"]["colab"]["gpuType"] == "T4"
    assert notebook["metadata"]["kernelspec"]["name"] == "python3"
    for cell in notebook["cells"]:
        assert cell["cell_type"] in {"markdown", "code"}
        assert isinstance(cell["source"], list) and cell["metadata"] == {}
        if cell["cell_type"] == "code":
            assert cell["outputs"] == [] and cell["execution_count"] is None


def test_IMG_1_4_notebook_cells_carry_the_bundle_and_call_run_py() -> None:
    notebook = _notebook()
    text = render(notebook)
    assert BUNDLE in text and SHA in text and "coco1k" in text
    code = _code(notebook)
    assert len(code) == 7, "GPU, bundle, unpack, torchao, install, train, result"
    assert any("python run.py {RESUME}" in c for c in code)
    assert any("pip uninstall -y -q torchao" in c for c in code), "E-038, in its own cell"
    assert any(f"{BUNDLE}-output.zip" in c or '"-output.zip"' in c for c in code)
    assert "files.download" in code[-1]
    assert not any("train_lora_steps" in c or "import torch" in c for c in code), (
        "only run.py trains"
    )


def test_IMG_1_4_notebook_passes_the_bundles_scan() -> None:
    text = render(_notebook())
    assert notebook_problems(text, ["/data"]) == []
    planted = text.replace("/content/bundle", "/data/models/sd-1.5", 1)
    assert notebook_problems(planted, ["/data"]), "the scan does find a host path"


def test_IMG_1_4_notebook_code_cells_are_valid_python() -> None:
    for source in _code(_notebook()):
        python = "\n".join(
            line for line in source.splitlines() if not line.lstrip().startswith("!")
        )
        ast.parse(python)


def test_IMG_1_4_notebook_names_the_drop_folder_as_shown() -> None:
    notebook = _notebook()
    assert ".\\imports" in "".join(notebook["cells"][0]["source"])
    last = _code(notebook)[-1]
    assert "DROP_FOLDER = '.\\\\imports'" in last, "a Python string that prints .\\imports"
    namespace: dict[str, str] = {}
    exec(next(line for line in last.splitlines() if line.startswith("DROP_FOLDER")), namespace)
    assert namespace["DROP_FOLDER"] == ".\\imports"
