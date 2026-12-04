"""Regression tests for third-party audit fixes (eval denominator, resume identity,
dev/unseen split guard, strict bundle freeze integrity, observable place metric,
and Surrogate Verifier hard-check completeness).

Run with:
    /mnt/hwdata/zly/miniconda3/bin/python tests/test_audit_fixes.py
"""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agentic_hand.skill_evolver import (
    SanitizedRollout,
    _candidate_observable_metrics,
    _enforce_hard_rubric_completeness,
    validate_dev_only_rollouts,
)
from agentic_hand.skill_manager import (
    freeze_role_skill_bundle,
    load_role_skill_bundle,
    verify_bundle_integrity,
)
from scripts.run_agentic_episode import _build_run_identity


def test_01_dev_guard_rejects_server_unseen_even_with_dev_label() -> None:
    """Server-authoritative `unseen` split must be rejected even if controller labeled it `dev`."""
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        # Case A: config_snapshot.json has server_scene_identity.generalization_split = unseen
        b1 = root / "outputs" / "dev-ep0-fake" / "trial_000"
        b1.mkdir(parents=True)
        (b1 / "trace.json").write_text("{}", encoding="utf-8")
        (b1.parent / "config_snapshot.json").write_text(
            json.dumps({
                "eval_split": "dev",
                "server_scene_identity": {"generalization_split": "unseen", "generalization_profile": "full"},
            }),
            encoding="utf-8",
        )
        try:
            validate_dev_only_rollouts([b1])
            raise AssertionError("Expected ValueError for server_scene_identity unseen!")
        except ValueError as e:
            assert "unseen" in str(e).lower(), str(e)

        # Case B: run_identity.json inside trial_000 has server_scene_identity.generalization_split = unseen
        b2 = root / "outputs" / "dev-ep0-fake2" / "trial_000"
        b2.mkdir(parents=True)
        (b2 / "trace.json").write_text("{}", encoding="utf-8")
        (b2.parent / "config_snapshot.json").write_text(json.dumps({"eval_split": "dev"}), encoding="utf-8")
        (b2 / "run_identity.json").write_text(
            json.dumps({
                "eval_split": "dev",
                "server_scene_identity": {"generalization_split": "unseen"},
            }),
            encoding="utf-8",
        )
        try:
            validate_dev_only_rollouts([b2])
            raise AssertionError("Expected ValueError for run_identity.json unseen!")
        except ValueError as e:
            assert "unseen" in str(e).lower(), str(e)

        # Case C: legitimate dev + seen passes
        b3 = root / "outputs" / "dev-ep0-ok" / "trial_000"
        b3.mkdir(parents=True)
        (b3 / "trace.json").write_text("{}", encoding="utf-8")
        (b3.parent / "config_snapshot.json").write_text(
            json.dumps({
                "eval_split": "dev",
                "server_scene_identity": {"generalization_split": "seen", "generalization_profile": "full"},
            }),
            encoding="utf-8",
        )
        audit = validate_dev_only_rollouts([b3])
        assert audit["dev_only_verified"] is True, audit
    print("  [PASS] test_01_dev_guard_rejects_server_unseen_even_with_dev_label")


def test_02_strict_bundle_freeze_integrity() -> None:
    """`require_frozen=True` must reject missing/partial `content_sha256` and post-freeze tampering."""
    with tempfile.TemporaryDirectory() as td:
        bdir = Path(td) / "test_bundle"
        bdir.mkdir()
        (bdir / "planner_skill.md").write_text("# planner\n", encoding="utf-8")
        (bdir / "thumb_skill.md").write_text("# thumb\n", encoding="utf-8")
        (bdir / "four_finger_skill.md").write_text("# four\n", encoding="utf-8")
        (bdir / "physical_rubric.json").write_text(json.dumps({"checks": []}), encoding="utf-8")

        # 1. frozen_for_test=True without content_sha256 -> FAIL
        (bdir / "manifest.json").write_text(json.dumps({"frozen_for_test": True}), encoding="utf-8")
        try:
            verify_bundle_integrity(load_role_skill_bundle(bdir), require_frozen=True)
            raise AssertionError("Expected ValueError when content_sha256 is missing")
        except ValueError as e:
            assert "content_sha256" in str(e), str(e)

        # 2. Proper freeze -> PASS
        freeze_role_skill_bundle(bdir, selection_rule="test")
        res = verify_bundle_integrity(load_role_skill_bundle(bdir), require_frozen=True)
        assert res["frozen_for_test"] is True and res["checksum_verified"] is True, res

        # 3. Partial content_sha256 (missing planner_skill.md) -> FAIL
        m = json.loads((bdir / "manifest.json").read_text(encoding="utf-8"))
        del m["content_sha256"]["planner_skill.md"]
        (bdir / "manifest.json").write_text(json.dumps(m), encoding="utf-8")
        try:
            verify_bundle_integrity(load_role_skill_bundle(bdir), require_frozen=True)
            raise AssertionError("Expected ValueError when content_sha256 is partial")
        except ValueError as e:
            assert "planner_skill.md" in str(e), str(e)

        # 4. Tamper with file after freeze -> FAIL
        freeze_role_skill_bundle(bdir, selection_rule="test")
        (bdir / "thumb_skill.md").write_text("# tampered\n", encoding="utf-8")
        try:
            verify_bundle_integrity(load_role_skill_bundle(bdir), require_frozen=True)
            raise AssertionError("Expected ValueError after file tampering")
        except ValueError as e:
            assert "integrity" in str(e).lower(), str(e)
    print("  [PASS] test_02_strict_bundle_freeze_integrity")


def test_03_observable_places_requires_confirmed_release() -> None:
    """`mean_completed_places` must NOT count failed/unreleased/IK-unreachable `place_object` calls."""
    ro = SanitizedRollout(
        rollout_id="R1",
        trial_dir=Path("/tmp/fake"),
        opaque_success=False,
        rounds=4,
        verify_rejections=0,
        termination="max_rounds",
        observable_rounds=[
            {"action": "place_object", "info": {"released": False, "ik_unreachable": True}},
            {"action": "place_object", "info": {"released": False, "release_stuck": True}},
            {"action": "place_object", "info": {"ik_unreachable": False}},  # missing released=True
            {"action": "place_object", "info": {"released": True}},  # only valid one
        ],
    )
    verdicts = {"R1": {"surrogate_pass": False, "progress_score": 0.5}}
    m = _candidate_observable_metrics([ro], verdicts, use_opaque_oracle=True)
    assert m["mean_completed_places"] == 1.0, m
    print("  [PASS] test_03_observable_places_requires_confirmed_release")


def test_04_surrogate_verifier_hard_check_completeness() -> None:
    """Omitting or failing any canonical `hard` check must force `surrogate_pass=False`."""
    rubric = [
        {"id": "H1", "severity": "hard", "criterion": "must place can 1"},
        {"id": "H2", "severity": "hard", "criterion": "must place can 2"},
        {"id": "S1", "severity": "soft", "criterion": "nice to have"},
    ]

    # Case 1: H2 omitted -> must force False and record missing_hard_checks
    v1 = _enforce_hard_rubric_completeness(
        {
            "surrogate_pass": True,
            "check_results": [
                {"id": "H1", "severity": "hard", "status": "attested_pass"},
            ],
        },
        rubric,
    )
    assert v1["surrogate_pass"] is False, v1
    assert v1.get("missing_hard_checks") == ["H2"], v1

    # Case 2: VLM tries to downgrade H2 to soft + fail -> canonical rubric says hard -> False
    v2 = _enforce_hard_rubric_completeness(
        {
            "surrogate_pass": True,
            "check_results": [
                {"id": "H1", "severity": "hard", "status": "attested_pass"},
                {"id": "H2", "severity": "soft", "status": "fail"},
            ],
        },
        rubric,
    )
    assert v2["surrogate_pass"] is False, v2

    # Case 3: Empty check_results with canonical hard checks -> False
    v3 = _enforce_hard_rubric_completeness({"surrogate_pass": True, "check_results": []}, rubric)
    assert v3["surrogate_pass"] is False, v3

    # Case 4: All canonical hard checks attested_pass (soft check failed) -> stays True
    v4 = _enforce_hard_rubric_completeness(
        {
            "surrogate_pass": True,
            "check_results": [
                {"id": "H1", "severity": "hard", "status": "attested_pass"},
                {"id": "H2", "severity": "hard", "status": "attested_pass"},
                {"id": "S1", "severity": "soft", "status": "fail"},
            ],
        },
        rubric,
    )
    assert v4["surrogate_pass"] is True, v4
    print("  [PASS] test_04_surrogate_verifier_hard_check_completeness")


def test_05_run_identity_changes_on_config_or_split_change() -> None:
    """Changing perception_mode, early_stop, or server split must alter `identity_sha256`."""
    cfg = {"llm": {"model": "test-model"}, "tasks": {"t1": {}}}
    base_meta = {
        "perception_mode": "sam3_multiview",
        "tactile_mode": "unfiltered_net",
        "eval_split": "dev",
        "official_success_early_stop": True,
        "server_scene_identity": {"generalization_split": "seen", "generalization_profile": "full"},
        "code_revision": {"git_commit": "abc123", "code_diff_sha256": "clean"},
    }
    id_base = _build_run_identity(base_meta, cfg, "t1")["identity_sha256"]

    m_gt = dict(base_meta, perception_mode="sim_gt")
    assert _build_run_identity(m_gt, cfg, "t1")["identity_sha256"] != id_base

    m_es = dict(base_meta, official_success_early_stop=False)
    assert _build_run_identity(m_es, cfg, "t1")["identity_sha256"] != id_base

    m_sp = dict(base_meta, server_scene_identity={"generalization_split": "unseen", "generalization_profile": "full"})
    assert _build_run_identity(m_sp, cfg, "t1")["identity_sha256"] != id_base
    print("  [PASS] test_05_run_identity_changes_on_config_or_split_change")


def test_06_incomplete_8gpu_batch_withholds_success_rate() -> None:
    """Verify run_8gpu_eval aggregation logic: incomplete batch must withhold `success_rate=None` and exit 2."""
    src = (ROOT / "scripts" / "run_8gpu_eval.py").read_text(encoding="utf-8")
    assert "batch_complete = (n_done >= n_req) and workers_ok" in src
    assert '"success_rate": round(n_succ / max(1, n_req), 4) if batch_complete else None' in src
    assert '"batch_status": "COMPLETE" if batch_complete else "INCOMPLETE_INVALID"' in src
    assert "if not batch_complete:" in src and "sys.exit(2)" in src
    print("  [PASS] test_06_incomplete_8gpu_batch_withholds_success_rate")


if __name__ == "__main__":
    print("Running third-party audit regression tests...")
    test_01_dev_guard_rejects_server_unseen_even_with_dev_label()
    test_02_strict_bundle_freeze_integrity()
    test_03_observable_places_requires_confirmed_release()
    test_04_surrogate_verifier_hard_check_completeness()
    test_05_run_identity_changes_on_config_or_split_change()
    test_06_incomplete_8gpu_batch_withholds_success_rate()
    print("ALL 6 AUDIT REGRESSION TESTS PASSED!")
