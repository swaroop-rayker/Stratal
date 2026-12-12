# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false
# pyright: reportUnknownArgumentType=false, reportMissingTypeStubs=false
"""Test only (TRANS-1.2): a small parallel-text split made by the real pipeline."""

from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from stratal.testing.harness import Runner
from stratal.testing.pipeline import PipelineApi


def parallel_split(
    runner: Runner, root: Path, slug: str, *, langs: tuple[str, str] = ("en", "hi"), train: int = 64
) -> str:
    """A parallel-text split with the files' own split: ``train`` train pairs, 8 + 8."""
    source = root / slug
    source.mkdir(parents=True)
    script = {"hi": "वाक्य संख्या {i} यहाँ है।", "kn": "ವಾಕ್ಯ ಸಂಖ್ಯೆ {i} ಇಲ್ಲಿದೆ."}
    src_lang, tgt_lang = langs

    def side(lang: str, i: int) -> str:
        return f"Sentence number {i} is here." if lang == "en" else script[lang].format(i=i)

    def write(name: str, numbers: range) -> None:
        rows = [{src_lang: side(src_lang, i), tgt_lang: side(tgt_lang, i)} for i in numbers]
        pq.write_table(pa.table({"translation": rows}), source / name)

    write("train-00000-of-00001.parquet", range(train))
    write("validation-00000-of-00001.parquet", range(1000, 1008))
    write("test-00000-of-00001.parquet", range(2000, 2008))
    job = PipelineApi(runner).run(
        {
            "dataset": slug,
            "source": {"path": str(source)},
            "dataset_type": "parallel_text",
            "stages": {
                "ingest": {
                    "pairs_text": {
                        "source_column": f"translation.{src_lang}",
                        "target_column": f"translation.{tgt_lang}",
                        "source_lang": src_lang,
                        "target_lang": tgt_lang,
                        "own_split": True,
                    }
                }
            },
        }
    )
    assert job["state"] == "completed", job
    return next(s["output_version_id"] for s in job["stages"] if s["name"] == "split")
