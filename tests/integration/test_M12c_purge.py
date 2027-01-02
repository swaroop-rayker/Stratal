"""DATA-3.6, RUN-1.11, REG-3.1, REG-1.5 (ADR-0024): deleting data permanently.

Against the real PostgreSQL, with real manifests and blobs in a temporary data folder:
the plan's closure and refusals, the run's row order and files, and the blob sweep.
Model rows are written directly (no training: this image has no PyTorch); the jobs that
"made" things are rows too. Through the API: the plan, the token check, the job queued.
"""

import os
import shutil
import time
import uuid
from collections.abc import Callable, Sequence
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import Engine, create_engine, func, select, text
from sqlalchemy.orm import Session

from stratal.api.app import create_app
from stratal.api.jobs import get_enqueue
from stratal.core.bus import Bus
from stratal.core.errors import ModelBusy, PlanChanged
from stratal.core.settings import get_settings
from stratal.data import registry
from stratal.data.commit import VersionRecord, commit_version
from stratal.data.ingest import IngestConfig, run_ingest
from stratal.db.engine import get_engine
from stratal.db.models import (
    Dataset,
    DatasetVersion,
    Derivation,
    Event,
    Job,
    JobStage,
    ModelLineage,
    ModelVersion,
)
from stratal.label.stage import pair_key
from stratal.pretrained.catalog import STAMP, get_model, model_dir
from stratal.purge import run as purge
from stratal.purge.plan import JobRange, Plan, PurgeRequest, build_plan
from stratal.registry import store
from stratal.registry.retention import InUse
from stratal.storage.blobs import BlobStore
from stratal.storage.derivations import KIND_CLIP_SCORE, KIND_PHASH
from stratal.storage.manifest import STATUS_ACCEPTED, iter_rows
from stratal.testing.fakes import ListSink, fake_version_identity
from stratal.testing.harness import Runner
from stratal.testing.synthetic import make_image_folder

pytestmark = [pytest.mark.integration]

NOTHING_IN_USE = InUse(reasons={})


class Events:
    def __init__(self) -> None:
        self.items: list[dict[str, Any]] = []

    def __call__(self, **fields: Any) -> None:
        self.items.append(fields)

    def messages(self) -> list[str]:
        return [str(e.get("message")) for e in self.items]


class Released:
    def __init__(self, busy: Sequence[str] = ()) -> None:
        self.calls: list[tuple[list[str], list[str]]] = []
        self.busy = list(busy)

    def __call__(self, models: Sequence[str], versions: Sequence[str]) -> dict[str, Any]:
        self.calls.append((list(models), list(versions)))
        return {"released": [m for m in models if m not in self.busy], "busy": self.busy}


class World:
    """Datasets, versions, jobs and models in one temporary data folder."""

    def __init__(self, tmp_path: Path) -> None:
        self.tmp = tmp_path
        self.data = tmp_path / "data"
        self.engine = get_engine()
        self.blobs = BlobStore(self.data)

    # ------------------------------------------------------------------ datasets
    def ingest(self, slug: str, folder: Path, job_id: str | None = None) -> str:
        result = run_ingest(
            source=folder,
            data_dir=self.data,
            config=IngestConfig(),
            derive=fake_version_identity,
            sink=ListSink(),
        )
        with Session(self.engine) as session, session.begin():
            dataset = registry.ensure_dataset(session, slug=slug, modality="image")
            registry.register_version(
                session,
                dataset=dataset,
                record=result.record,
                new_blob_bytes=result.new_blob_bytes,
                created_by_job_id=job_id,
            )
        return result.record.version_id

    def child(self, parent: str, stage: str, **config: int) -> str:
        with Session(self.engine) as session:
            row = session.get(DatasetVersion, parent)
            assert row is not None
            manifest, dataset_id = row.manifest_path, row.dataset_id
        record: VersionRecord = commit_version(
            data_dir=self.data,
            stage=stage,
            parent_version_id=parent,
            rows=iter_rows(self.data / manifest),
            config=config,
            derive=fake_version_identity,
            sink=ListSink(),
        )
        with Session(self.engine) as session, session.begin():
            dataset = session.get(Dataset, dataset_id)
            assert dataset is not None
            registry.register_version(session, dataset=dataset, record=record, new_blob_bytes=0)
        return record.version_id

    def manifest(self, version_id: str) -> Path:
        with Session(self.engine) as session:
            row = session.get(DatasetVersion, version_id)
            assert row is not None
            return self.data / row.manifest_path

    def hashes(self, version_id: str) -> set[str]:
        return {
            str(r["sha256"])
            for r in iter_rows(self.manifest(version_id), columns=["sha256", "status"])
            if r["status"] == STATUS_ACCEPTED
        }

    def age_blobs(self, seconds: float = 3600) -> None:
        """Files written before the sweep started, as in life (rule 9's cutoff)."""
        past = time.time() - seconds
        for path in (self.data / "blobs").rglob("*"):
            if path.is_file():
                os.utime(path, (past, past))

    # ------------------------------------------------------------------ jobs and models
    def job(
        self, job_id: str, *, state: str = "completed", kind: str = "pipeline", **more: Any
    ) -> str:
        with Session(self.engine) as session, session.begin():
            session.add(Job(id=job_id, kind=kind, state=state, spec={"kind": kind}, **more))
        folder = self.data / "jobs" / job_id
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "events.jsonl").write_text("{}\n", encoding="utf-8")
        return job_id

    def lineage(self, lineage_id: str, slug: str) -> str:
        with Session(self.engine) as session, session.begin():
            dataset_id = session.scalar(select(Dataset.id).where(Dataset.slug == slug))
            assert dataset_id is not None
            session.add(
                ModelLineage(
                    id=lineage_id,
                    key_hash=f"key-{lineage_id}",
                    name=f"mlp on {slug}",
                    task="classification",
                    model_spec={"name": "mlp"},
                    dataset_id=dataset_id,
                    input_shape=[3, 32, 32],
                    classes=["a", "b"],
                    parameters=1000,
                )
            )
        return lineage_id

    def model(
        self,
        version_id: str,
        lineage_id: str,
        *,
        state: str = "trained",
        parent: str | None = None,
        on: str | None = None,
        job_id: str | None = None,
    ) -> str:
        folder = store.version_folder(lineage_id, version_id)
        (self.data / folder).mkdir(parents=True, exist_ok=True)
        (self.data / folder / store.WEIGHTS_FILE).write_bytes(b"w" * 4096)
        with Session(self.engine) as session, session.begin():
            session.add(
                ModelVersion(
                    id=version_id,
                    lineage_id=lineage_id,
                    state=state,
                    weights_status="present",
                    parent_version_id=parent,
                    job_id=job_id,
                    dataset_version_id=on,
                    config={},
                    config_hash="0" * 64,
                    weights_path=folder,
                    weights_bytes=4096,
                )
            )
        return version_id

    # ------------------------------------------------------------------ purge
    def plan(self, use: InUse = NOTHING_IN_USE, **request: Any) -> Plan:
        with Session(self.engine) as session:
            return build_plan(session, PurgeRequest(**request), data_dir=self.data, use=use)

    def purge(
        self,
        *,
        token: str | None = None,
        release: Callable[..., dict[str, Any]] | None = None,
        use: InUse = NOTHING_IN_USE,
        **request: Any,
    ) -> tuple[dict[str, Any], Events]:
        events = Events()
        metrics = purge.run(
            self.engine,
            self.data,
            events,
            request=PurgeRequest(**request),
            token=token if token is not None else self.plan(use, **request).token,
            use=lambda _session: use,
            release=release or Released(),
            started=datetime.now(UTC),
        )
        return dict(metrics), events

    def count(self, model: Any, *where: Any) -> int:
        with Session(self.engine) as session:
            return int(session.scalar(select(func.count()).select_from(model).where(*where)) or 0)


@pytest.fixture
def world(bus: Bus, tmp_path: Path) -> World:
    return World(tmp_path)


def _two_datasets(world: World) -> tuple[str, str, str, str]:
    """``a`` (ingest → clean) and ``b`` (ingest), sharing three images."""
    folder_a = make_image_folder(world.tmp / "a", valid=6, seed=1).root
    folder_b = world.tmp / "b"
    folder_b.mkdir()
    for path in sorted((folder_a / "valid").iterdir())[:3]:
        shutil.copy(path, folder_b / path.name)
    extra = make_image_folder(world.tmp / "b-extra", valid=2, seed=9).root
    for path in (extra / "valid").iterdir():
        shutil.copy(path, folder_b / f"x-{path.name}")
    a_raw = world.ingest("set-a", folder_a)
    a_clean = world.child(a_raw, "clean", threshold=4)
    b_raw = world.ingest("set-b", folder_b)
    return a_raw, a_clean, b_raw, str(folder_b)


# ---------------------------------------------------------------------------- datasets


def test_DATA_3_6_a_dataset_goes_whole_and_shared_blobs_stay(world: World) -> None:
    a_raw, a_clean, b_raw, _ = _two_datasets(world)
    shared = world.hashes(a_raw) & world.hashes(b_raw)
    only_a = world.hashes(a_raw) - world.hashes(b_raw)
    assert len(shared) == 3 and only_a
    world.age_blobs()
    manifests = [world.manifest(a_raw), world.manifest(a_clean), world.manifest(b_raw)]

    plan = world.plan(datasets=["set-a"])
    view = plan.view()
    assert view["counts"]["datasets"] == 1 and view["counts"]["versions"] == 2
    assert {v["why"] for v in view["versions"]} == {"in set-a"}
    assert view["sweep"] is True and view["blocked"] == []

    metrics, events = world.purge(datasets=["set-a"])

    assert metrics["datasets_deleted"] == 1 and metrics["versions_deleted"] == 2
    assert world.count(Dataset, Dataset.slug == "set-a") == 0
    assert world.count(DatasetVersion, DatasetVersion.version_id.in_([a_raw, a_clean])) == 0
    assert all(world.blobs.exists(h) for h in world.hashes(b_raw))  # INV-04 for b
    assert not any(world.blobs.exists(h) for h in only_a)
    assert any("Swept the blob store" in m for m in events.messages())
    assert int(metrics["bytes_freed"]) > 0
    assert [m.exists() for m in manifests] == [False, False, True]


def test_DATA_3_6_a_version_takes_its_later_versions_and_keeps_its_parent(world: World) -> None:
    a_raw, a_clean, *_ = _two_datasets(world)
    a_label = world.child(a_clean, "label", batch_size=8)

    view = world.plan(versions=[a_clean]).view()
    whys = {v["version_id"]: v["why"] for v in view["versions"]}
    assert whys == {a_clean: "selected", a_label: f"a later version of {a_clean}"}
    assert view["counts"]["datasets"] == 0

    world.purge(versions=[a_clean])
    assert world.count(DatasetVersion, DatasetVersion.version_id == a_raw) == 1
    assert world.count(DatasetVersion, DatasetVersion.version_id.in_([a_clean, a_label])) == 0
    # INV-03 holds for what is left, and the dataset itself stays.
    assert world.count(Dataset, Dataset.slug == "set-a") == 1


def test_DATA_3_6_a_version_a_model_used_is_refused_and_the_refusal_climbs(
    world: World,
) -> None:
    a_raw, a_clean, *_ = _two_datasets(world)
    a_label = world.child(a_clean, "label", batch_size=8)
    world.lineage("ml_one", "set-a")
    world.model("mv_base0000001", "ml_one", state="base")
    world.model("mv_trained0001", "ml_one", parent="mv_base0000001", on=a_label)

    plan = world.plan(versions=[a_raw])
    blocked = {b.id: b for b in plan.blocked}
    assert plan.empty
    assert blocked[a_label].reason.startswith("models were trained on it")
    assert blocked[a_label].by == ["mv_trained0001"]
    assert blocked[a_clean].reason == f"its later version {a_label} is kept"
    assert blocked[a_raw].reason == f"its later version {a_label} is kept"  # the cause

    whole = world.plan(datasets=["set-a"])
    assert whole.empty and whole.blocked[0].reason.startswith("models were trained on it")
    assert whole.blocked[0].by == ["ml_one"]

    # With its models, the dataset goes: they are deleted first, in the same transaction.
    both = world.plan(datasets=["set-a"], lineages=["ml_one"])
    assert both.blocked == [] and len(both.version_ids) == 3
    world.purge(datasets=["set-a"], lineages=["ml_one"])
    assert world.count(ModelLineage) == 0 and world.count(ModelVersion) == 0
    assert not (world.data / store.REGISTRY_DIR / "ml_one").exists()


def test_DATA_3_6_an_unfinished_job_keeps_the_versions_it_uses(world: World) -> None:
    _, a_clean, *_ = _two_datasets(world)
    world.job("job_0001", state="running", input_version_id=a_clean)

    plan = world.plan(versions=[a_clean])
    assert plan.empty
    assert plan.blocked[0].reason == "an unfinished job uses it"
    assert plan.blocked[0].by == ["job_0001"]


def test_DATA_3_6_a_changed_plan_is_refused_before_anything_goes(world: World) -> None:
    a_raw, a_clean, *_ = _two_datasets(world)
    token = world.plan(versions=[a_raw]).token
    world.child(a_clean, "label", batch_size=8)  # one more version would go now

    with pytest.raises(PlanChanged):
        world.purge(versions=[a_raw], token=token)
    assert world.count(DatasetVersion, DatasetVersion.version_id == a_raw) == 1


# ---------------------------------------------------------------------------- the sweep


def test_DATA_3_6_the_sweep_keeps_what_a_running_job_may_still_name(world: World) -> None:
    """Rule 9: a job that started before the sweep may hold blobs its manifest does not
    name yet; reusing a blob refreshes its time, so it is judged as new."""
    _, _, b_raw, _ = _two_datasets(world)
    orphan = world.blobs.put_bytes(b"nothing names this").sha256
    old = world.blobs.put_bytes(b"nothing names this either").sha256
    world.age_blobs()
    world.job("job_0042", state="running", started_at=datetime.now(UTC) - timedelta(minutes=5))
    recent = world.blobs.put_bytes(b"the running job wrote this").sha256
    assert world.blobs.put_bytes(b"nothing names this").created is False  # reused: touched

    _, events = world.purge(datasets=["set-a"])

    assert world.blobs.exists(recent) and world.blobs.exists(orphan)
    assert not world.blobs.exists(old)
    sweep = next(e for e in events.items if e.get("substage") == "sweep")
    assert sweep["metrics"]["blob_files_too_recent"] == 2

    with Session(world.engine) as session, session.begin():
        job = session.get(Job, "job_0042")
        assert job is not None
        job.state = "completed"
    world.age_blobs()
    world.purge(versions=[b_raw])
    assert not world.blobs.exists(recent) and not world.blobs.exists(orphan)
    assert world.blobs.total_bytes() == 0


def test_DATA_3_6_cached_facts_about_gone_images_are_dropped(world: World) -> None:
    a_raw, _, b_raw, _ = _two_datasets(world)
    only_a = sorted(world.hashes(a_raw) - world.hashes(b_raw))
    shared = sorted(world.hashes(a_raw) & world.hashes(b_raw))
    pair = pair_key(only_a[0], "a red picture")  # keyed by the pair, never by a file
    with Session(world.engine) as session, session.begin():
        for sha in (only_a[0], shared[0]):
            session.add(Derivation(kind=KIND_PHASH, input_hash=sha, params_hash="p", value="00"))
        session.add(Derivation(kind=KIND_CLIP_SCORE, input_hash=pair, params_hash="p", value=0.31))
    world.age_blobs()

    world.purge(datasets=["set-a"])

    left = {d for d in world_scalars(world, select(Derivation.input_hash))}
    assert shared[0] in left and only_a[0] not in left
    assert pair in left  # E-029: a CLIP score is not a file's fact; the sweep keeps it


def world_scalars(world: World, query: Any) -> list[Any]:
    with Session(world.engine) as session:
        return list(session.scalars(query))


# ---------------------------------------------------------------------------- jobs


def test_RUN_1_11_finished_jobs_go_and_what_they_made_stays(world: World) -> None:
    world.job("job_0001")
    folder_a = make_image_folder(world.tmp / "a", valid=4, seed=2).root
    raw = world.ingest("set-a", folder_a, job_id="job_0001")
    with Session(world.engine) as session, session.begin():
        session.add(
            Event(
                event_uid=uuid.uuid4(),
                ts=datetime.now(UTC),
                job_id="job_0001",
                stage="ingest",
                type="log",
                level="INFO",
                message="ingested",
            )
        )

    metrics, _ = world.purge(jobs=["job_0001"])

    assert metrics["jobs_deleted"] == 1
    assert world.count(Job) == 0 and world.count(Event, Event.job_id == "job_0001") == 0
    assert not (world.data / "jobs" / "job_0001").exists()
    with Session(world.engine) as session:
        version = session.get(DatasetVersion, raw)
        assert version is not None and version.created_by_job_id is None


def test_RUN_1_11_a_period_takes_its_finished_jobs_and_keeps_the_running(world: World) -> None:
    now = datetime.now(UTC)
    world.job("job_0001", created_at=now - timedelta(days=2))
    world.job("job_0002", created_at=now - timedelta(hours=30), state="failed")
    world.job("job_0003", created_at=now - timedelta(hours=26), state="running")
    world.job("job_0004", created_at=now - timedelta(hours=1))  # another period
    world.job("job_0005", created_at=now - timedelta(hours=28), state="running", kind="purge")
    period = {"created_from": now - timedelta(days=3), "created_to": now - timedelta(hours=24)}

    plan = world.plan(job_range=period)
    assert plan.job_ids == {"job_0001", "job_0002"}
    assert [(b.id, b.reason) for b in plan.blocked] == [("job_0003", "it is running")]

    world.purge(job_range=JobRange(**period).model_dump())
    assert sorted(world_scalars(world, select(Job.id))) == ["job_0003", "job_0004", "job_0005"]


def test_RUN_1_11_a_job_that_trained_a_model_goes_and_the_model_stays(world: World) -> None:
    folder_a = make_image_folder(world.tmp / "a", valid=4, seed=2).root
    raw = world.ingest("set-a", folder_a)
    world.job("job_0007", kind="train")
    with Session(world.engine) as session, session.begin():
        session.add(
            JobStage(
                job_id="job_0007",
                idx=0,
                name="train",
                queue="gpu",
                status="completed",
                config={},
                config_hash="0" * 64,
            )
        )
    world.lineage("ml_one", "set-a")
    world.model("mv_base0000001", "ml_one", state="base", job_id=None)
    world.model("mv_trained0001", "ml_one", parent="mv_base0000001", on=raw, job_id="job_0007")

    world.purge(jobs=["job_0007"])

    with Session(world.engine) as session:
        version = session.get(ModelVersion, "mv_trained0001")
        assert version is not None and version.job_id is None
        assert version.weights_status == "present"
    assert world.count(JobStage) == 0


# ---------------------------------------------------------------------------- models


def _models(world: World) -> None:
    folder_a = make_image_folder(world.tmp / "a", valid=4, seed=2).root
    raw = world.ingest("set-a", folder_a)
    world.lineage("ml_one", "set-a")
    world.model("mv_base0000001", "ml_one", state="base")
    world.model("mv_first000001", "ml_one", parent="mv_base0000001", on=raw)
    world.model("mv_second00001", "ml_one", parent="mv_first000001", on=raw)


def test_REG_3_1_a_lineage_goes_with_its_folder(world: World) -> None:
    _models(world)
    view = world.plan(lineages=["ml_one"]).view()
    assert view["lineages"][0]["versions"] == 3 and view["lineages"][0]["bytes"] >= 3 * 4096

    metrics, _ = world.purge(lineages=["ml_one"])

    assert metrics["lineages_deleted"] == 1 and metrics["model_versions_deleted"] == 3
    assert world.count(ModelLineage) == 0 and world.count(ModelVersion) == 0
    assert not (world.data / store.REGISTRY_DIR / "ml_one").exists()
    assert world.count(Dataset) == 1  # what it was trained on stays


def test_REG_3_1_more_lineages_than_the_connection_pool_go_at_once(world: World) -> None:
    """E-030: the purge held one connection per lineage, so from 15 on (the pool's 5 and its
    overflow of 10) it waited for itself until the pool timed out, and nothing was deleted."""
    raw = world.ingest("set-a", make_image_folder(world.tmp / "a", valid=4, seed=2).root)
    names = [f"ml_many{n:02d}" for n in range(20)]
    for n, name in enumerate(names):
        world.lineage(name, "set-a")
        world.model(f"mv_many{n:08d}", name, on=raw)
    url = world.engine.url
    small = create_engine(url, pool_size=1, max_overflow=1, pool_timeout=2)
    world.engine = small
    try:
        metrics, _ = world.purge(lineages=names)
        assert small.pool.checkedout() == 0  # type: ignore[attr-defined]
    finally:
        small.dispose()
        world.engine = get_engine()
    assert metrics["lineages_deleted"] == 20 and metrics["model_versions_deleted"] == 20
    assert world.count(ModelLineage) == 0
    assert list((world.data / store.REGISTRY_DIR).iterdir()) == []


def _free(engine: Engine, lineage_id: str) -> bool:
    """Whether another process could take the lineage's lock now."""
    with engine.connect() as other:
        key = {"key": f"stratal:lineage:{lineage_id}"}
        call = "SELECT pg_try_advisory_{}(hashtextextended(:key, 0))"
        return bool(other.execute(text(call.format("xact_lock")), key).scalar_one())


def test_REG_3_1_every_lineage_is_locked_and_released_whatever_happens(world: World) -> None:
    """INV-16 with one connection: all the locks are held for the block, and none is left on
    the pooled connection afterwards, also when the block fails."""
    names = [f"ml_lock{n:02d}" for n in range(20)]
    with store.holding_lineages(world.engine, [*reversed(names), names[0]]):
        assert not any(_free(world.engine, name) for name in names)
        assert _free(world.engine, "ml_other")
    assert all(_free(world.engine, name) for name in names)
    with pytest.raises(RuntimeError), store.holding_lineages(world.engine, names):
        raise RuntimeError("the block failed")
    assert all(_free(world.engine, name) for name in names)
    with store.holding_lineages(world.engine, []):
        pass


def test_REG_3_1_a_version_goes_and_its_successor_is_relinked(world: World) -> None:
    _models(world)
    world.purge(model_versions=["mv_first000001"])
    with Session(world.engine) as session:
        second = session.get(ModelVersion, "mv_second00001")
        assert second is not None and second.parent_version_id == "mv_base0000001"
    assert not (world.data / store.version_folder("ml_one", "mv_first000001")).exists()
    assert (world.data / store.version_folder("ml_one", "mv_second00001")).exists()


def test_REG_3_1_refusals_name_their_cause(world: World) -> None:
    _models(world)
    base = world.plan(model_versions=["mv_base0000001"])
    assert base.blocked[0].reason == "a base goes only with its whole model (INV-13)"

    loaded = InUse(reasons={"mv_second00001": "loaded for inference on the gpu"})
    plan = world.plan(loaded, lineages=["ml_one"])
    assert plan.empty and "loaded for inference" in plan.blocked[0].reason

    world.lineage("ml_two", "set-a")
    world.model("mv_base0000002", "ml_two", state="base")
    world.model("mv_tuned000001", "ml_two", parent="mv_first000001")  # a fine-tune (RUN-1.10)
    tuned = world.plan(lineages=["ml_one"])
    assert tuned.empty and tuned.blocked[0].by == ["mv_tuned000001"]
    assert world.plan(lineages=["ml_one", "ml_two"]).blocked == []

    unknown = InUse(reasons={}, unknown="Redis did not answer")
    assert world.plan(unknown, model_versions=["mv_second00001"]).empty


# ---------------------------------------------------------------------------- downloads


def _pulled(world: World, name: str) -> Path:
    entry = get_model(name)
    folder = model_dir(world.data / "models", entry)
    folder.mkdir(parents=True)
    (folder / entry.files[0].path).parent.mkdir(parents=True, exist_ok=True)
    (folder / entry.files[0].path).write_bytes(b"m" * 2048)
    (folder / STAMP).write_text("{}", encoding="utf-8")
    return folder


def test_REG_1_5_removing_a_download_releases_it_and_removes_its_files(world: World) -> None:
    folder = _pulled(world, "bge-small-en-v1.5")
    view = world.plan(pretrained=["bge-small-en-v1.5", "blip-large"]).view()
    assert [p["name"] for p in view["pretrained"]] == ["bge-small-en-v1.5"]
    assert view["pretrained"][0]["bytes"] >= 2048 and view["pretrained"][0]["stops"]
    assert view["blocked"][0]["reason"] == "not pulled: nothing to remove"

    released = Released()
    metrics, _ = world.purge(pretrained=["bge-small-en-v1.5"], release=released)

    assert released.calls == [(["bge-small-en-v1.5"], [])]
    assert metrics["pretrained_removed"] == 1 and not folder.exists()


def test_REG_1_5_a_download_a_running_stage_loads_is_kept(world: World) -> None:
    _pulled(world, "bge-small-en-v1.5")
    world.job("job_0009", state="running")
    with Session(world.engine) as session, session.begin():
        session.add(
            JobStage(
                job_id="job_0009",
                idx=0,
                name="index",
                queue="cpu",
                status="running",
                config={},
                config_hash="0" * 64,
            )
        )
    plan = world.plan(pretrained=["bge-small-en-v1.5"])
    assert plan.empty and plan.blocked[0].by == ["job_0009"]


def test_REG_1_5_a_model_inference_is_answering_with_stops_the_purge(world: World) -> None:
    folder = _pulled(world, "qwen3-1.7b-q4km")
    with pytest.raises(ModelBusy):
        world.purge(pretrained=["qwen3-1.7b-q4km"], release=Released(busy=["qwen3-1.7b-q4km"]))
    assert folder.exists()


# ---------------------------------------------------------------------------- the API


class Api:
    def __init__(self) -> None:
        self.queued: list[Any] = []
        app = create_app()
        app.dependency_overrides[get_enqueue] = lambda: self.queued.append
        self.client = TestClient(app)


def test_DATA_3_6_the_api_plans_checks_the_token_and_queues_a_job(world: World) -> None:
    world.data = get_settings().data_dir  # the API's own data folder
    raw = world.ingest("api-set", make_image_folder(world.tmp / "a", valid=3, seed=4).root)
    api = Api()
    request = {"datasets": ["api-set"]}

    plan = api.client.post("/api/v1/purge/plan", json=request).json()
    assert plan["counts"] == {
        "datasets": 1,
        "versions": 1,
        "jobs": 0,
        "lineages": 0,
        "model_versions": 0,
        "pretrained": 0,
        "generations": 0,
        "encode_caches": 0,
        "bundles": 0,
        "packs": 0,
        "blocked": 0,
    }
    world.child(raw, "clean", threshold=2)  # what the dataset holds changed since

    stale = api.client.post("/api/v1/purge/run", json={"request": request, "token": plan["token"]})
    assert stale.status_code == 409 and stale.json()["code"] == "plan_changed"
    fresh = stale.json()["plan"]
    assert fresh["counts"]["versions"] == 2 and fresh["token"] != plan["token"]
    assert api.queued == []

    queued = api.client.post(
        "/api/v1/purge/run", json={"request": request, "token": fresh["token"]}
    )
    assert queued.status_code == 202, queued.text
    assert queued.json()["kind"] == "purge" and len(api.queued) == 1

    nothing = {"datasets": ["no-such-set"]}
    token = api.client.post("/api/v1/purge/plan", json=nothing).json()["token"]
    refused = api.client.post("/api/v1/purge/run", json={"request": nothing, "token": token})
    assert refused.status_code == 422
    assert api.client.post("/api/v1/purge/plan", json={}).status_code == 422


def test_REG_1_5_the_api_lists_the_downloaded_models(world: World) -> None:
    listed = Api().client.get("/api/v1/pretrained-models").json()
    names = {item["name"]: item for item in listed["items"]}
    assert set(names) >= {"qwen3-1.7b-q4km", "bge-small-en-v1.5", "blip-large"}
    llm = names["qwen3-1.7b-q4km"]
    assert llm["role"] == "llm" and llm["pull_command"].endswith("qwen3-1.7b-q4km")
    assert llm["catalog_bytes"] > 0


def test_DATA_3_6_the_purge_job_runs_end_to_end(world: World, runner: Runner) -> None:
    """The ``purge`` stage on the CPU queue, as a worker runs it: inference is not up
    here, so it is unreachable, which only matters for downloaded models."""
    world.data = get_settings().data_dir
    raw = world.ingest("job-set", make_image_folder(world.tmp / "a", valid=3, seed=5).root)
    manifest = world.manifest(raw)
    hashes = world.hashes(raw)
    world.age_blobs()
    api = Api()
    request = {"datasets": ["job-set"]}
    token = api.client.post("/api/v1/purge/plan", json=request).json()["token"]
    job_id = api.client.post("/api/v1/purge/run", json={"request": request, "token": token}).json()[
        "id"
    ]

    runner.queue.extend(api.queued)
    runner.run_queued()
    runner.collect()

    job = runner.job(job_id)
    assert job["state"] == "completed", job
    assert world.count(Dataset, Dataset.slug == "job-set") == 0 and not manifest.exists()
    assert not any(world.blobs.exists(h) for h in hashes)
    messages = [e["message"] for e in runner.events(job_id)]
    assert any(m.startswith("Deleted 1 dataset: job-set") for m in messages)
    assert any(m.startswith("Freed ") for m in messages)


# ---------------------------------------------------------------------------- M14's files


def _split(world: World, tmp: Path, slug: str) -> str:
    source = make_image_folder(tmp / slug, valid=3, corrupt=0).root
    return world.child(world.ingest(slug, source), "split")


def _bundle(world: World, run_id: str, version: str | None, state: str = "exported") -> Path:
    from stratal.db.models import RemoteRun

    path = world.data / "bundles" / f"{run_id}.zip"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"z" * 5000)
    with Session(world.engine) as session, session.begin():
        session.add(
            RemoteRun(
                id=run_id,
                dataset_version_id=version,
                config={"rank": 8},
                seed=1,
                base_model="sd-1.5@x",
                bundle_path=f"bundles/{run_id}.zip",
                bundle_bytes=5000,
                bundle_sha256="0" * 64,
                state=state,
            )
        )
    return path


def _cache(world: World, version: str | None) -> Path:
    from stratal.image.encode_stage import cache_key, cache_path

    base = get_model("sd-1.5")
    key = cache_key(version, base.name, base.revision, 512) if version else uuid.uuid4().hex[:24]
    path = cache_path(world.data, key)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"c" * 3000)
    return path


def test_IMG_1_4_a_purged_split_takes_its_bundles_and_caches_and_the_run_row_stays(
    world: World, tmp_path: Path
) -> None:
    from stratal.db.models import RemoteRun

    split = _split(world, tmp_path, "lora-gone")
    zip_path = _bundle(world, "rr_aaaaaaaaaaaa", split)
    cache = _cache(world, split)
    view = world.plan(versions=[split]).view()
    assert [b["id"] for b in view["bundles"]] == ["rr_aaaaaaaaaaaa"]
    assert view["bundles"][0]["why"] == f"its split {split} goes"
    assert [c["split_version_id"] for c in view["encode_caches"]] == [split]
    assert view["bytes_to_free"] >= 8000

    metrics, events = world.purge(versions=[split])

    assert metrics["bundles_deleted"] == 1 and metrics["encode_caches_deleted"] == 1
    assert not zip_path.exists() and not cache.exists()
    with Session(world.engine) as session:
        row = session.get(RemoteRun, "rr_aaaaaaaaaaaa")
        assert row is not None, "the remote run's row stays (ADR-0027 rule 10)"
        assert row.dataset_version_id is None and row.bundle_path is None
    assert any("Deleted 1 bundle: rr_aaaaaaaaaaaa" in m for m in events.messages())


def test_IMG_1_4_bundles_go_all_or_only_the_imported(world: World, tmp_path: Path) -> None:
    split = _split(world, tmp_path, "lora-keep")
    waiting = _bundle(world, "rr_bbbbbbbbbbbb", split)
    done = _bundle(world, "rr_cccccccccccc", split, state="imported")
    assert [b["id"] for b in world.plan(bundles="imported").view()["bundles"]] == [
        "rr_cccccccccccc"
    ]
    world.purge(bundles="imported")
    assert waiting.exists() and not done.exists()
    world.purge(bundles="all")
    assert not waiting.exists()


def test_IMG_1_2_encode_caches_go_all_or_only_the_orphaned(world: World, tmp_path: Path) -> None:
    split = _split(world, tmp_path, "lora-cache")
    live, orphan = _cache(world, split), _cache(world, None)
    view = world.plan(encode_caches="orphaned").view()
    assert [c["why"] for c in view["encode_caches"]] == ["its split was deleted"]
    world.purge(encode_caches="orphaned")
    assert live.exists() and not orphan.exists()
    world.purge(encode_caches="all")
    assert not live.exists()


def test_IMG_1_1_generated_images_go_all_or_before_a_date_and_a_running_one_stays(
    world: World,
) -> None:
    from stratal.db.models import Generation

    now = datetime.now(UTC)
    world.job("job_gen_running", state="running", kind="generate")
    for gid, age, job in (
        ("gen_000000000001", 10, None),
        ("gen_000000000002", 1, None),
        ("gen_000000000003", 10, "job_gen_running"),
    ):
        folder = world.data / "generated" / gid
        folder.mkdir(parents=True)
        (folder / "0.png").write_bytes(b"p" * 1000)
        with Session(world.engine) as session, session.begin():
            session.add(
                Generation(
                    id=gid, job_id=job, prompt="a cat", seed=1, images=1, steps=25,
                    guidance=7.5, scheduler="dpm_solver_pp", size=512, base_model="sd-1.5@x",
                    created_at=now - timedelta(days=age),
                )
            )  # fmt: skip
    view = world.plan(generations={"before": (now - timedelta(days=5)).isoformat()}).view()
    assert view["generations"][0]["count"] == 1 and view["generations"][0]["bytes"] == 1000
    assert [b["id"] for b in view["blocked"]] == ["gen_000000000003"]
    metrics, _ = world.purge(generations={"before": (now - timedelta(days=5)).isoformat()})
    assert metrics["generations_deleted"] == 1
    assert not (world.data / "generated" / "gen_000000000001").exists()
    assert (world.data / "generated" / "gen_000000000002").exists()
    world.purge(generations={})
    assert world.count(Generation) == 1, "only the running one is kept"


def test_REG_1_3_a_marian_base_is_not_removed_while_a_translation_adapter_holds_weights(
    world: World, tmp_path: Path
) -> None:
    """TRANS-1.2, ADR-0028 rule 21: opus-mt-en-hi as SD 1.5 (REG-2.8)."""
    folder = _pulled(world, "opus-mt-en-hi")
    split = _split(world, tmp_path, "marian-base")
    lineage = world.lineage("ml_marian00000", "marian-base")
    version = world.model("mv_adapter0002", lineage, on=split)
    base = get_model("opus-mt-en-hi")
    with Session(world.engine) as session, session.begin():
        row = session.get(ModelVersion, version)
        assert row is not None
        row.weights_kind = "adapter"
        row.base_model = f"{base.name}@{base.revision}"
    view = world.plan(pretrained=["opus-mt-en-hi"]).view()
    assert view["pretrained"] == [] and view["blocked"][0]["by"] == [version]
    world.purge(model_versions=[version])
    names = [p["name"] for p in world.plan(pretrained=["opus-mt-en-hi"]).view()["pretrained"]]
    assert names == ["opus-mt-en-hi"]
    assert folder.exists()


def test_REG_1_3_sd_1_5_is_not_removed_while_an_adapter_holds_weights(
    world: World, tmp_path: Path
) -> None:
    folder = _pulled(world, "sd-1.5")
    split = _split(world, tmp_path, "lora-base")
    lineage = world.lineage("ml_lora000000", "lora-base")
    version = world.model("mv_adapter0001", lineage, on=split)
    base = get_model("sd-1.5")
    with Session(world.engine) as session, session.begin():
        row = session.get(ModelVersion, version)
        assert row is not None
        row.weights_kind = "adapter"
        row.base_model = f"{base.name}@{base.revision}"
    view = world.plan(pretrained=["sd-1.5"]).view()
    assert view["pretrained"] == [] and view["blocked"][0]["by"] == [version]
    world.purge(model_versions=[version])
    assert [p["name"] for p in world.plan(pretrained=["sd-1.5"]).view()["pretrained"]] == ["sd-1.5"]
    assert folder.exists()
