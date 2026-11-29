"""DATA-3.6, RUN-1.11, ADR-0024 rules 1 and 9: what a purge request accepts, the plan's
token, and the blob store refreshing a reused file's time for the sweep's cutoff."""

import os
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from pydantic import ValidationError

from stratal.purge.plan import JobRange, Plan, PurgeRequest
from stratal.storage.blobs import BlobStore


def test_DATA_3_6_a_request_names_at_least_one_thing() -> None:
    with pytest.raises(ValidationError, match="at least one"):
        PurgeRequest()
    with pytest.raises(ValidationError):
        PurgeRequest.model_validate({"datasets": ["a"], "everything": True})
    assert PurgeRequest(pretrained=["blip-large"]).pretrained == ["blip-large"]


def test_RUN_1_11_a_period_ends_after_it_starts() -> None:
    now = datetime.now(UTC)
    with pytest.raises(ValidationError, match="after"):
        JobRange(created_from=now, created_to=now)
    period = JobRange(created_from=now - timedelta(days=1), created_to=now)
    assert PurgeRequest(job_range=period).job_range == period


def test_DATA_3_6_the_token_names_what_goes_in_any_order() -> None:
    one = Plan(version_ids={"ds_b", "ds_a"}, job_ids={"job_0002"}, dataset_ids={4: "set-a"})
    two = Plan(version_ids={"ds_a", "ds_b"}, job_ids={"job_0002"}, dataset_ids={9: "set-a"})
    assert one.token == two.token and len(one.token) == 24
    assert Plan(version_ids={"ds_a"}).token != one.token
    assert Plan(job_ids={"ds_a"}).token != Plan(version_ids={"ds_a"}).token
    assert Plan().empty and not one.empty
    assert one.view()["sweep"] is True and Plan(job_ids={"j"}).view()["sweep"] is False


@pytest.mark.parametrize("how", ["bytes", "file"])
def test_DATA_3_6_reusing_a_blob_refreshes_its_time(tmp_path: Path, how: str) -> None:
    store = BlobStore(tmp_path)
    first = store.put_bytes(b"the same bytes")
    path = store.path_for(first.sha256)
    past = time.time() - 3600
    os.utime(path, (past, past))
    if how == "bytes":
        again = store.put_bytes(b"the same bytes")
    else:
        source = tmp_path / "source.bin"
        source.write_bytes(b"the same bytes")
        again = store.put_file(source)
    assert again.created is False and again.sha256 == first.sha256
    assert path.stat().st_mtime > past + 3000
    assert path.read_bytes() == b"the same bytes"
