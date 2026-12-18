"""Offline verification tests executing all four runnable Tarka cookbooks."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Any

COOKBOOKS_DIR = Path(__file__).resolve().parent.parent / "cookbooks"


def _load_cookbook(filename: str) -> Any:
    path = COOKBOOKS_DIR / filename
    spec = importlib.util.spec_from_file_location(path.stem, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_cookbook_01_rag_hallucination_guard() -> None:
    mod = _load_cookbook("01_rag_hallucination_guard.py")
    res = mod.run_demo(live=False)
    assert res["grounded_verdict"] == "SUPPORTED"
    assert res["hallucinated_verdict"] == "INSUFFICIENT_ABSTAIN"


def test_cookbook_02_agent_policy_arbitrator() -> None:
    mod = _load_cookbook("02_agent_policy_arbitrator.py")
    res = mod.run_demo(live=False)
    assert res["header_trap_verdict"] == "REFUTED"
    assert res["exception_verdict"] == "SUPPORTED"


def test_cookbook_03_multi_region_compliance() -> None:
    mod = _load_cookbook("03_multi_region_compliance.py")
    res = mod.run_demo(live=False)
    assert res["verdict"] == "CONDITIONAL_CONFLICT"
    assert res["conflict_preserved"] is True
    assert res["n_perspectives"] == 2


def test_cookbook_04_agent_gate_pattern() -> None:
    mod = _load_cookbook("04_agent_gate_pattern.py")
    res = mod.run_demo(live=False)
    assert res == {
        "allow": "execute_tool",
        "block": "block_and_log",
        "conflict": "escalate_policy_conflict",
        "abstain": "request_human_approval",
    }
