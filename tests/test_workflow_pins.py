"""Regression checks for workflow supply-chain pins."""

from __future__ import annotations

import re
from pathlib import Path

from src.gnn_upstream import GNN_UPSTREAM_REVISION

PROJECT_ROOT = Path(__file__).resolve().parent.parent
WORKFLOW_DIR = PROJECT_ROOT / ".github" / "workflows"
PINNED_ACTION = re.compile(r"^[^@\s]+@[0-9a-f]{40}$")
EXPECTED_SETUP_JULIA = "4c0cb0fce8556fdb04a90347310e5db8b1f98fb9"
GNN_REPOSITORY = "ActiveInferenceInstitute/Generalized_Notation_Notation"


def _workflows() -> dict[str, str]:
    return {
        path.name: path.read_text(encoding="utf-8")
        for path in sorted(WORKFLOW_DIR.glob("*.yml"))
    }


def test_workflow_actions_are_commit_pinned() -> None:
    workflows = _workflows()
    assert workflows
    for name, text in workflows.items():
        actions = re.findall(r"^\s*uses:\s*(\S+)", text, flags=re.MULTILINE)
        assert actions, f"{name} defines no action references"
        for action in actions:
            if action.startswith("./"):
                continue
            assert PINNED_ACTION.fullmatch(action), (
                f"{name}: {action!r} is not pinned to a full commit SHA"
            )


def test_setup_julia_is_pinned_to_expected_commit() -> None:
    for name, text in _workflows().items():
        pins = re.findall(r"uses:\s*julia-actions/setup-julia@(\S+)", text)
        assert pins, f"{name} does not set up Julia"
        assert set(pins) == {EXPECTED_SETUP_JULIA}


def test_gnn_checkout_pins_documented_revision() -> None:
    assert GNN_UPSTREAM_REVISION == "46459949944e3217f8a6a804d4ff8c52829ef275"
    assert GNN_UPSTREAM_REVISION in (PROJECT_ROOT / "docs/scholarship.md").read_text(
        encoding="utf-8"
    )
    for name, text in _workflows().items():
        steps = re.split(r"\n\s+- name:", text)
        gnn_steps = [step for step in steps if f"repository: {GNN_REPOSITORY}" in step]
        assert len(gnn_steps) == 1, f"{name} must have exactly one GNN checkout"
        pin = re.search(r"^\s+ref:\s*(\S+)", gnn_steps[0], flags=re.MULTILINE)
        assert pin is not None, f"{name} GNN checkout has no fixed ref"
        assert pin.group(1) == GNN_UPSTREAM_REVISION
