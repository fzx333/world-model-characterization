"""analysis/rq3_lingbot61.py (RQ3 stage 22): simulated kept sets, power tables, keyframe checks. No run needed."""

import sys

import pytest

from wmh.config import PROJECT_ROOT, policy_tag

pd = pytest.importorskip("pandas")
pytest.importorskip("matplotlib")
sys.path.insert(0, str(PROJECT_ROOT / "analysis"))
import rq3_lingbot61 as m  # noqa: E402


def test_arms_hold_17_chunks_and_tags_match():
    assert all(c["sink"] + c["window"] + c.get("k", 0) == 17 for c in m.ARMS.values())
    assert {a: policy_tag(c) for a, c in m.ARMS.items()} == m.TAGS


def test_kept_table_reproduces_stage_21_and_separates_the_arms_late():
    k = m.kept_table().set_index(["window", "arm"]).dist_to_kept_mean
    old = pd.read_csv(PROJECT_ROOT / "figures/rq3_lingbot17_split/kept.csv").set_index("arm").dist_to_kept_mean
    for arm in old.index:
        assert k["18-37", arm] == pytest.approx(old[arm], abs=1e-4)
    late = k["38-60"]
    assert late["1+2+14"] < late["1+4+12"] < late["1+8+8"] < late["1+12+4"] < late["sink_window 1+16"]


def test_power_and_quantiles():
    assert m.t_quantile(0.05, 39) == pytest.approx(m.r.T975[39], abs=2e-3)
    assert m.t_quantile(0.025, 39) == pytest.approx(2.331, abs=2e-3)
    p = m.power_table(draws=4000)
    null = p[p.effect == 0]
    assert null.p_shown_last_step.between(0.035, 0.065).all() and null.p_shown_first_step.between(0.008, 0.027).all()
    assert (p.p_shown_first_step <= p.p_shown_last_step).all()


def test_checks_count_identical_keyframes(tmp_path):
    rel = "lingbot/w/full/clean-seed1"
    for name, n, odd in (("runs", 61, None), ("twin", 61, 5), ("gate", 38, None), ("ref", 38, None)):
        kf = tmp_path / name / rel / "keyframes"
        kf.mkdir(parents=True)
        (kf.parent / "DONE").touch()
        for c in range(n):
            (kf / f"chunk{c:04d}.png").write_bytes(b"x" if c == odd else bytes([c]))
    t = m.checks(*(tmp_path / x for x in ("runs", "twin", "gate", "ref")))
    assert t.identical.tolist() == [38, 38, 60] and t.files.tolist() == [38, 38, 61]
