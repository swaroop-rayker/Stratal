# pyright: basic, reportMissingImports=false
"""What importing LangGraph adds to ``inference`` (NFR-2, ADR-0025 rule 23)."""

import sys
import time
from pathlib import Path


def rss_mib() -> float:
    return int(Path("/proc/self/statm").read_text().split()[1]) * 4096 / 2**20


import faiss  # noqa: E402, F401
import fastapi  # noqa: E402, F401
import sentence_transformers  # noqa: E402, F401
import sklearn.linear_model  # noqa: E402, F401
import sqlalchemy  # noqa: E402, F401

import stratal.inference.app  # noqa: E402
import stratal.inference.holder  # noqa: E402, F401

before, started = rss_mib(), time.monotonic()
from langgraph.graph import StateGraph  # noqa: E402, F401

print(f"before {before:.0f} MiB, LangGraph adds {rss_mib() - before:.1f} MiB", end=" ")
print(f"in {time.monotonic() - started:.1f} s; langsmith loaded: {'langsmith' in sys.modules}")
