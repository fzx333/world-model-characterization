from wmh.config import CONFIG_ROOT, expand_experiment, expand_sweep, filter_specs, policy_tag


def test_expand_sweep():
    out = expand_sweep({"name": "sink_window", "sink": 1, "window": [2, 4, 8]})
    assert [p["window"] for p in out] == [2, 4, 8]
    assert all(p["sink"] == 1 for p in out)


def test_policy_tag():
    assert policy_tag({"name": "full"}) == "full"
    assert policy_tag({"name": "sink_window", "window": 8, "sink": 1}) == "sink_window-sink1-window8"


def test_rq2_grid_skips_unsupported_policies():
    specs = expand_experiment(CONFIG_ROOT / "experiments" / "rq2_sweep.yaml")
    hy = filter_specs(specs, ["model=hyworld"])
    assert {s.policy_tag for s in hy} == {"native"}
    lingbot = filter_specs(specs, ["model=lingbot"])
    assert len(lingbot) == 2 + 5   # full, native, 5 window sizes
    assert len({s.run_id for s in specs}) == len(specs)
