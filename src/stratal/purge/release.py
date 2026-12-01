"""Ask the inference service to let go of what a purge deletes (ADR-0024 rule 6).

Standard library only: the purge runs on the CPU worker, which reaches ``inference`` on
the default network (``ollama`` is on the internal ``llm`` network, reachable only from
``inference``).
"""

import json
import urllib.error
import urllib.request
from collections.abc import Sequence
from typing import Any


def release_http(
    inference_url: str, models: Sequence[str], versions: Sequence[str], *, timeout_s: float
) -> dict[str, Any]:
    """``POST /release``: unload and forget ``models`` (downloaded models) and drop cached
    ``versions`` (RAG indexes, image vectors). ``{"busy": [...]}`` lists models it is
    answering with; unreachable means nothing is loaded there (``unreachable: true``)."""
    if not models and not versions:
        return {"released": [], "busy": []}
    body = json.dumps({"models": list(models), "versions": list(versions)}).encode()
    request = urllib.request.Request(
        f"{inference_url}/release",
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout_s) as response:
            answer: dict[str, Any] = dict(json.loads(response.read()))
            return answer
    except urllib.error.HTTPError as exc:
        if exc.code == 404:  # an older service without /release
            return {"released": [], "busy": [], "unreachable": True}
        raise
    except (urllib.error.URLError, TimeoutError, ConnectionError):
        return {"released": [], "busy": [], "unreachable": True}
