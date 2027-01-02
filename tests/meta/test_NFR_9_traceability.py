"""NFR-9: every P0 requirement has at least one automated test named with its ID.

Two checks (ADR-0010):
1. SPEC.md still has the line format this test (and people) rely on.
2. Every item ticked in MILESTONES.md that names a ``test_<ID>_*`` pattern has
   at least one real test function with that prefix. A requirement cannot be
   marked done without its test.
"""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SPEC = ROOT / "docs" / "SPEC.md"
MILESTONES = ROOT / "docs" / "MILESTONES.md"
TESTS = ROOT / "tests"

REQUIREMENT = re.compile(
    r"^- \*\*(?P<id>[A-Z]+-\d+\.\d+)\*\* `\[(?P<priority>P\d)\]\[(?P<phase>\d+)\]`", re.M
)
TICKED_TEST = re.compile(r"^- \[x\] .*?`(?P<prefix>test_[A-Za-z0-9_]+?)_\*`", re.M)
TEST_FUNCTION = re.compile(r"^\s*def (test_\w+)\(", re.M)
FRONTEND = ROOT / "frontend" / "src"
FRONTEND_TEST = re.compile(r"""\btest\(\s*["'](test_\w+)["']""")


def _requirements() -> dict[str, tuple[str, str]]:
    text = SPEC.read_text(encoding="utf-8")
    return {m["id"]: (m["priority"], m["phase"]) for m in REQUIREMENT.finditer(text)}


def _test_names() -> set[str]:
    names: set[str] = set()
    for path in TESTS.rglob("test_*.py"):
        names.update(TEST_FUNCTION.findall(path.read_text(encoding="utf-8")))
    # Vitest tests (M6 on) are named the same way: test("test_MON_4_1_...", ...).
    for path in FRONTEND.rglob("*.test.ts*"):
        names.update(FRONTEND_TEST.findall(path.read_text(encoding="utf-8")))
    return names


def test_NFR_9_spec_requirements_are_machine_readable() -> None:
    requirements = _requirements()

    assert len(requirements) == 173, (
        "111 from the input, DATA-6.1, DATA-4.1 to DATA-4.8, DATA-1.5, RUN-1.10, "
        "DATA-7.1 to DATA-7.5; M12c (CL-19): DATA-3.6, DATA-3.7, RUN-1.11, REG-1.5, REG-3.1, "
        "LLM-1.2; 2026-12-23 (T-E, for M16): BUILD-2.1 to BUILD-2.10, REG-1.9, REG-1.10; "
        "2026-12-26: REG-1.11; M17 (phase 7): DATA-4.9, DATA-4.10, RUN-1.16, RUN-1.21, LLM-6.1, "
        "EVAL-1.7; M18 (phase 8): RUN-1.17, RUN-1.18, IMG-1.5, EVAL-1.8; "
        "M19 (phase 9): DATA-5.7, RUN-1.19, RUN-1.20, EVAL-1.9; "
        "M19b (phase 9 extension): RUN-1.22, EVAL-1.10; "
        "M20 (phase 10): RUN-1.12, RUN-1.13, ML-1.6, REG-1.6, REG-1.7, EVAL-1.5; "
        "M21 (phase 11): DATA-1.6, RUN-1.14, RUN-1.15, REG-1.8, EVAL-1.6"
    )
    assert requirements["DATA-3.6"] == ("P1", "2")
    assert requirements["LLM-1.2"] == ("P2", "3")
    assert requirements["DATA-4.1"] == ("P0", "1")
    assert requirements["DATA-4.8"] == ("P2", "1")
    assert requirements["DATA-1.1"] == ("P0", "1")
    assert requirements["REG-2.11"] == ("P1", "2")
    p0 = [rid for rid, (priority, _) in requirements.items() if priority == "P0"]
    assert len(p0) > 50


def test_NFR_9_ticked_milestone_items_have_named_tests() -> None:
    ticked = [m["prefix"] for m in TICKED_TEST.finditer(MILESTONES.read_text(encoding="utf-8"))]
    names = _test_names()

    missing = [
        prefix for prefix in ticked if not any(name.startswith(f"{prefix}_") for name in names)
    ]

    assert not missing, f"ticked in MILESTONES.md but no such test exists: {missing}"


def test_NFR_9_every_phase_1_p0_requirement_has_a_named_test() -> None:
    """M7's acceptance check: no phase-1 P0 requirement without a ``test_<ID>_*`` test.

    Whether those tests pass is checked by running the suite; this checks they exist.
    """
    requirements = _requirements()
    names = _test_names()
    phase_1_p0 = sorted(
        r for r, (priority, phase) in requirements.items() if (priority, phase) == ("P0", "1")
    )

    untested = [
        rid
        for rid in phase_1_p0
        if not any(
            name.startswith(f"test_{rid.replace('-', '_').replace('.', '_')}_") for name in names
        )
    ]

    assert len(phase_1_p0) == 31
    assert not untested, f"phase-1 P0 requirements with no named test: {untested}"


def test_NFR_9_test_ids_refer_to_real_requirements() -> None:
    requirements = _requirements()
    known = {rid.replace("-", "_").replace(".", "_") for rid in requirements}
    pattern = re.compile(
        r"^test_((?:DATA|LABEL|RUN|BUILD|ML|HPO|REG|EVAL|LLM|IMG|TRANS|UI|MON)_\d+_\d+)_"
    )

    unknown = sorted({m.group(1) for name in _test_names() if (m := pattern.match(name))} - known)

    assert not unknown, f"tests name requirement IDs that are not in SPEC.md: {unknown}"


def test_NFR_9_every_phase_2_p0_requirement_has_a_named_test() -> None:
    """M11's acceptance check (MILESTONES.md, M11): no phase-2 P0 requirement without a
    ``test_<ID>_*`` test. Whether they pass is checked by running the suite."""
    requirements = _requirements()
    names = _test_names()
    phase_2_p0 = sorted(
        r for r, (priority, phase) in requirements.items() if (priority, phase) == ("P0", "2")
    )

    untested = [
        rid
        for rid in phase_2_p0
        if not any(
            name.startswith(f"test_{rid.replace('-', '_').replace('.', '_')}_") for name in names
        )
    ]

    assert len(phase_2_p0) == 32
    assert not untested, f"phase-2 P0 requirements with no named test: {untested}"


def test_NFR_9_every_phase_3_p0_requirement_has_a_named_test() -> None:
    """M13's acceptance check (MILESTONES.md, M13): no phase-3 P0 requirement without a
    ``test_<ID>_*`` test. Whether they pass is checked by running the suite."""
    requirements = _requirements()
    names = _test_names()
    phase_3_p0 = sorted(
        r for r, (priority, phase) in requirements.items() if (priority, phase) == ("P0", "3")
    )

    untested = [
        rid
        for rid in phase_3_p0
        if not any(
            name.startswith(f"test_{rid.replace('-', '_').replace('.', '_')}_") for name in names
        )
    ]

    assert phase_3_p0 == ["LLM-1.1", "LLM-2.1", "LLM-2.2", "LLM-3.1"]
    assert not untested, f"phase-3 P0 requirements with no named test: {untested}"


def test_NFR_9_every_phase_4_p0_requirement_has_a_named_test() -> None:
    """M14's acceptance check (MILESTONES.md, M14): no phase-4 P0 requirement (IMG-1.1,
    IMG-1.2) without a ``test_<ID>_*`` test; the P1 ones (IMG-1.3, IMG-1.4) have theirs too.
    Whether they pass is checked by running the suite."""
    requirements = _requirements()
    names = _test_names()
    phase_4 = sorted(r for r, (_, phase) in requirements.items() if phase == "4")
    p0 = [r for r in phase_4 if requirements[r][0] == "P0"]

    untested = [
        rid
        for rid in phase_4
        if not any(
            name.startswith(f"test_{rid.replace('-', '_').replace('.', '_')}_") for name in names
        )
    ]

    assert p0 == ["IMG-1.1", "IMG-1.2"]
    assert not untested, f"phase-4 requirements with no named test: {untested}"


def test_NFR_9_every_phase_5_requirement_has_a_named_test() -> None:
    """M15's acceptance check (MILESTONES.md, M15): no phase-5 requirement, P0 or P1, without
    a ``test_<ID>_*`` test. Whether they pass is checked by running the suite."""
    requirements = _requirements()
    names = _test_names()
    phase_5 = sorted(r for r, (_, phase) in requirements.items() if phase == "5")

    untested = [
        rid
        for rid in phase_5
        if not any(
            name.startswith(f"test_{rid.replace('-', '_').replace('.', '_')}_") for name in names
        )
    ]

    assert phase_5 == ["DATA-5.4", "EVAL-1.4", "TRANS-1.1", "TRANS-1.2", "UI-1.1"]
    assert not untested, f"phase-5 requirements with no named test: {untested}"


def test_NFR_9_every_phase_6_requirement_has_a_named_test() -> None:
    """M16's acceptance check (MILESTONES.md, M16): no phase-6 requirement (BUILD-2.1 to
    BUILD-2.10, REG-1.9, REG-1.10) without a ``test_<ID>_*`` test. Whether they pass is
    checked by running the suite."""
    requirements = _requirements()
    names = _test_names()
    phase_6 = sorted(r for r, (_, phase) in requirements.items() if phase == "6")

    untested = [
        rid
        for rid in phase_6
        if not any(
            name.startswith(f"test_{rid.replace('-', '_').replace('.', '_')}_") for name in names
        )
    ]

    assert phase_6 == [
        "BUILD-2.1",
        "BUILD-2.10",
        "BUILD-2.2",
        "BUILD-2.3",
        "BUILD-2.4",
        "BUILD-2.5",
        "BUILD-2.6",
        "BUILD-2.7",
        "BUILD-2.8",
        "BUILD-2.9",
        "REG-1.10",
        "REG-1.11",
        "REG-1.9",
    ]
    assert not untested, f"phase-6 requirements with no named test: {untested}"


def test_NFR_9_every_phase_7_requirement_has_a_named_test() -> None:
    """M17's acceptance check (MILESTONES.md, M17): no phase-7 requirement (DATA-4.9,
    RUN-1.16, RUN-1.21, LLM-6.1, EVAL-1.7) without a ``test_<ID>_*`` test."""
    requirements = _requirements()
    names = _test_names()
    phase_7 = sorted(r for r, (_, phase) in requirements.items() if phase == "7")

    untested = [
        rid
        for rid in phase_7
        if not any(
            name.startswith(f"test_{rid.replace('-', '_').replace('.', '_')}_") for name in names
        )
    ]

    assert phase_7 == ["DATA-4.10", "DATA-4.9", "EVAL-1.7", "LLM-6.1", "RUN-1.16", "RUN-1.21"]
    assert not untested, f"phase-7 requirements with no named test: {untested}"


def test_NFR_9_every_phase_8_requirement_has_a_named_test() -> None:
    """M18's acceptance check (MILESTONES.md, M18): no phase-8 requirement (RUN-1.17,
    RUN-1.18, IMG-1.5, EVAL-1.8) without a ``test_<ID>_*`` test."""
    requirements = _requirements()
    names = _test_names()
    phase_8 = sorted(r for r, (_, phase) in requirements.items() if phase == "8")

    untested = [
        rid
        for rid in phase_8
        if not any(
            name.startswith(f"test_{rid.replace('-', '_').replace('.', '_')}_") for name in names
        )
    ]

    assert phase_8 == ["EVAL-1.8", "IMG-1.5", "RUN-1.17", "RUN-1.18"]
    assert not untested, f"phase-8 requirements with no named test: {untested}"


def test_NFR_9_every_phase_9_requirement_has_a_named_test() -> None:
    """M19's acceptance check (MILESTONES.md, M19): no phase-9 requirement (DATA-5.7,
    RUN-1.19, RUN-1.20, EVAL-1.9) without a ``test_<ID>_*`` test."""
    requirements = _requirements()
    names = _test_names()
    phase_9 = sorted(r for r, (_, phase) in requirements.items() if phase == "9")

    untested = [
        rid
        for rid in phase_9
        if not any(
            name.startswith(f"test_{rid.replace('-', '_').replace('.', '_')}_") for name in names
        )
    ]

    assert phase_9 == ["DATA-5.7", "EVAL-1.10", "EVAL-1.9", "RUN-1.19", "RUN-1.20", "RUN-1.22"]
    assert not untested, f"phase-9 requirements with no named test: {untested}"


def test_NFR_9_every_phase_10_requirement_has_a_named_test() -> None:
    """M20's acceptance check (MILESTONES.md, M20): no phase-10 requirement (RUN-1.12,
    RUN-1.13, ML-1.6, REG-1.6, REG-1.7, EVAL-1.5) without a ``test_<ID>_*`` test."""
    requirements = _requirements()
    names = _test_names()
    phase_10 = sorted(r for r, (_, phase) in requirements.items() if phase == "10")

    untested = [
        rid
        for rid in phase_10
        if not any(
            name.startswith(f"test_{rid.replace('-', '_').replace('.', '_')}_") for name in names
        )
    ]

    assert phase_10 == ["EVAL-1.5", "ML-1.6", "REG-1.6", "REG-1.7", "RUN-1.12", "RUN-1.13"]
    assert not untested, f"phase-10 requirements with no named test: {untested}"


def test_NFR_9_every_phase_11_requirement_has_a_named_test() -> None:
    """M21's acceptance check (MILESTONES.md, M21): no phase-11 requirement (DATA-1.6,
    EVAL-1.6, REG-1.8, RUN-1.14, RUN-1.15) without a ``test_<ID>_*`` test."""
    requirements = _requirements()
    names = _test_names()
    phase_11 = sorted(r for r, (_, phase) in requirements.items() if phase == "11")

    untested = [
        rid
        for rid in phase_11
        if not any(
            name.startswith(f"test_{rid.replace('-', '_').replace('.', '_')}_") for name in names
        )
    ]

    assert phase_11 == ["DATA-1.6", "EVAL-1.6", "REG-1.8", "RUN-1.14", "RUN-1.15"]
    assert not untested, f"phase-11 requirements with no named test: {untested}"
