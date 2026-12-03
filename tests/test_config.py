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
    n_workloads = len({s.workload_name for s in specs})
    assert len(lingbot) == (2 + 5) * n_workloads   # full, native, 5 window sizes
    assert len({s.run_id for s in specs}) == len(specs)


def test_multi_case_workload_config_resolves_by_name():
    from wmh.config import expand_workload_config, resolve

    cfgs = expand_workload_config({"name": "w_{case}", "builder": "loop", "base_cases": [5, 7]})
    assert [(c["name"], c["base_case"]) for c in cfgs] == [("w_5", 5), ("w_7", 7)]
    assert all("base_cases" not in c for c in cfgs)
    cfg = resolve("workloads", "rq2_loop_53")
    assert cfg["base_case"] == 53 and cfg["builder"] == "loop"


def test_workload_grid_expands_with_cases():
    from wmh.config import expand_workload_config, resolve

    cfgs = expand_workload_config({"name": "s_{case}_{first}_m{mirror:d}", "builder": "turn_swing",
                                   "base_cases": [5], "grid": {"first": ["left", "right"], "mirror": [False, True]}})
    assert [c["name"] for c in cfgs] == ["s_5_left_m0", "s_5_left_m1", "s_5_right_m0", "s_5_right_m1"]
    assert cfgs[1]["mirror"] is True and cfgs[1]["first"] == "left" and "grid" not in cfgs[1]
    assert resolve("workloads", "cam_swing_88_right_m1")["mirror"] is True


def test_policy_entry_restricted_to_workloads():
    specs = expand_experiment(CONFIG_ROOT / "experiments" / "rq3_retention.yaml")
    sw = filter_specs(specs, ["policy=sink_window-sink1-window8"])
    assert sorted(s.workload_name for s in sw) == ["rq2_loop_5", "rq2_loop_72"]
    assert all("workloads" not in s.policy for s in specs)   # not a policy parameter: same tag as rq2_sweep
    # stage 1 + stage 2 (readmit), each with 2 regression repeats; stage 3: coverage x 2 + the seed-1 ceiling;
    # stage 4: a second random readmit draw; stage 5: budget 17 per-scene random (irreversible, readmit), overlap readmit;
    # stage 6: coverage gap 17 (irreversible); stage 7: coverage gap 9 (irreversible); stage 8: per-scene gap 9 and 17;
    # stage 9: per-scene gap 5; stage 10: per-scene gap 5 split 1+1+3 and 1+3+1; stage 13: per-scene gap 17 split
    # 1+4+12 and 1+1+15; stage 14: per-scene gap 1+2+6 (budget 9) and 1+2+30 (budget 33); stage 17: the split at 33,
    # 1+4+28, 1+8+24 and 1+16+16
    # stage 19: the blind test at 25, 1+2+22 and 1+8+16
    assert len(specs) == 6 * 20 + 2 * 2 + 3 * 20 + 20 + 3 * 20 + 20 + 20 + 2 * 20 + 20 + 2 * 20 + 2 * 20 + 2 * 20 + 3 * 20 + 2 * 20
    stage19 = filter_specs(specs, [f"policy=coverage-k{24 - w}-per_sceneTrue-sink1-spreadgap-window{w}" for w in (2, 8)])
    assert len(stage19) == 2 * 20 and {s.seed for s in stage19} == {0}
    stage17 = filter_specs(specs, [f"policy=coverage-k{32 - w}-per_sceneTrue-sink1-spreadgap-window{w}" for w in (4, 8, 16)])
    assert len(stage17) == 3 * 20 and {s.seed for s in stage17} == {0}
    stage14 = filter_specs(specs, ["policy=coverage-k6-per_sceneTrue-sink1-spreadgap-window2",     # 1+2+6
                                   "policy=coverage-k30-per_sceneTrue-sink1-spreadgap-window2"])   # 1+2+30
    assert len(stage14) == 2 * 20 and {s.seed for s in stage14} == {0}
    stage13 = filter_specs(specs, ["policy=coverage-k12-per_sceneTrue-sink1-spreadgap-window4",    # 1+4+12
                                   "policy=coverage-k15-per_sceneTrue-sink1-spreadgap-window1"])   # 1+1+15
    assert len(stage13) == 2 * 20 and {s.seed for s in stage13} == {0}
    assert len(filter_specs(specs, ["policy=sink_window-readmitTrue-sink1-window8"])) == 2
    assert len({s.run_id for s in specs}) == len(specs)


def test_policy_entry_with_own_seeds():
    specs = expand_experiment(CONFIG_ROOT / "experiments" / "rq3_retention.yaml")
    full = filter_specs(specs, ["policy=full"])
    assert len(full) == 20 and {s.seed for s in full} == {1}
    assert all("seeds" not in s.policy for s in specs)   # not a policy parameter: tag `full`, as in rq2_sweep
    assert {s.seed for s in specs if s.policy["name"] != "full"} == {0}


def test_repeated_filter_key_is_or():
    specs = expand_experiment(CONFIG_ROOT / "experiments" / "rq3_retention.yaml")
    stage3 = filter_specs(specs, ["model=matrixgame", "policy=full",
                                  "policy=coverage-k4-readmitTrue-sink1-spreadeven-window4",
                                  "policy=coverage-k4-readmitTrue-sink1-spreadstratified-window4"])
    assert len(stage3) == 3 * 20
    assert filter_specs(specs, ["model=lingbot", "policy=full"]) == []


def test_rq3_retention_oab_experiment():
    # RQ3 stage 11: the per-scene spread rule at 9 and 17 on the 5 out-and-back scenes, plus the seed-1 ceiling;
    # stage 15: every arm on 15 more scenes, whose rq2_sweep-style sessions (full seed 0, native, sink_window) run here;
    # stage 16: seed 1 of the five points at budget 9 on the new scenes; stage 17: the split at 33 on all 20 scenes;
    # stage 19: 1+2+22 and 1+8+16 at 25, all 20 scenes (seed 0) and the new ones (seed 1)
    specs = expand_experiment(CONFIG_ROOT / "experiments" / "rq3_retention_oab.yaml")
    old = {f"rq2_oab_{c}" for c in (83, 103, 141, 151, 168)}
    new = {f"rq3_oab_{c}" for c in (70, 71, 97, 99, 101, 146, 149, 158, 160, 165, 169, 171, 175, 176, 178)}
    assert len(specs) == 16 * 20 + 7 * 15 + 5 * 15 + 2 * 15 and len({s.run_id for s in specs}) == len(specs)
    assert {s.workload_name for s in specs} == old | new
    full = filter_specs(specs, ["policy=full"])
    assert sorted((s.seed, s.workload_name in new) for s in full) == [(0, True)] * 15 + [(1, False)] * 5 + [(1, True)] * 15
    for tag in ("coverage-k4-per_sceneTrue-sink1-spreadgap-window4", "coverage-k8-per_sceneTrue-sink1-spreadgap-window8"):
        assert len(filter_specs(specs, [f"policy={tag}", "seed=0"])) == 20    # same tags as the loop runs of stage 8
    stage12 = filter_specs(specs, ["policy=coverage-k4-per_sceneTrue-sink1-spreadgap-window12",    # 1+12+4
                                   "policy=coverage-k12-per_sceneTrue-sink1-spreadgap-window4"])   # 1+4+12
    assert len(stage12) == 2 * 20 and {s.seed for s in stage12} == {0}
    stage13 = filter_specs(specs, ["policy=coverage-k14-per_sceneTrue-sink1-spreadgap-window2",    # 1+2+14
                                   "policy=coverage-k15-per_sceneTrue-sink1-spreadgap-window1"])   # 1+1+15
    assert len(stage13) == 2 * 20 and {s.seed for s in stage13} == {0}
    stage14 = filter_specs(specs, ["policy=coverage-k6-per_sceneTrue-sink1-spreadgap-window2",     # 1+2+6
                                   "policy=coverage-k30-per_sceneTrue-sink1-spreadgap-window2", "seed=0"])   # 1+2+30
    assert len(stage14) == 2 * 20
    stage15 = filter_specs(specs, ["policy=coverage-k2-per_sceneTrue-sink1-spreadgap-window6",     # 1+6+2
                                   "policy=coverage-k5-per_sceneTrue-sink1-spreadgap-window3", "seed=0"])    # 1+3+5
    assert len(stage15) == 2 * 20
    stage17 = filter_specs(specs, [f"policy=coverage-k{32 - w}-per_sceneTrue-sink1-spreadgap-window{w}" for w in (4, 8, 16)])
    assert len(stage17) == 3 * 20 and {s.seed for s in stage17} == {0}       # 1+4+28, 1+8+24, 1+16+16
    stage19 = filter_specs(specs, [f"policy=coverage-k{24 - w}-per_sceneTrue-sink1-spreadgap-window{w}" for w in (2, 8)])
    assert len(stage19) == 2 * 20 + 2 * 15 and sum(s.seed for s in stage19) == 2 * 15
    assert {s.workload_name for s in stage19 if s.seed == 1} == new
    # stage 16: seed 1 at 9 on the new scenes only, the same five tags as the seed-0 split curve at 9
    at9 = {"sink_window-sink1-window8", *(f"coverage-k{k}-per_sceneTrue-sink1-spreadgap-window{8 - k}" for k in (2, 4, 5, 6))}
    seed1 = [s for s in specs if s.seed == 1 and s.policy["name"] != "full" and s not in stage19]
    assert len(seed1) == 5 * 15 and {s.policy_tag for s in seed1} == at9 and {s.workload_name for s in seed1} == new
    assert all(len(filter_specs(specs, [f"policy={t}", "seed=0"])) == (15 if t.startswith("sink") else 20) for t in at9)
    # the new scenes' baselines carry rq2_sweep's tags, on the new scenes only
    sweep = filter_specs(expand_experiment(CONFIG_ROOT / "experiments" / "rq2_sweep.yaml"), ["model=matrixgame"])
    base = [s for s in specs if s.seed == 0 and s.policy["name"] in ("native", "sink_window", "full")]
    assert {s.workload_name for s in base} == new and len(base) == 7 * 15
    assert {s.policy_tag for s in base} == {s.policy_tag for s in sweep}


def test_rq3_lingbot17_experiment():
    # RQ3 stage 20: LingBot at 17, one seed of its own per scene (a seed is one noise tensor, shared by the scenes)
    specs = expand_experiment(CONFIG_ROOT / "experiments" / "rq3_lingbot17.yaml")
    assert len(specs) == 3 * 40 + 20 + 3 and len({s.run_id for s in specs}) == len(specs)
    assert all(not {"seeds", "workloads", "max_chunks"} & set(s.policy) for s in specs)    # none is a policy parameter
    own = [s for s in specs if s.seed != 0]
    tags = {"full", "sink_window-sink1-window16", "coverage-k14-per_sceneTrue-sink1-spreadgap-window2"}
    for tag in tags:
        g = filter_specs(own, [f"policy={tag}"])
        assert len(g) == 40 and sorted(s.seed for s in g) == list(range(1, 41))    # all seeds different
    by_scene = {}
    for s in own:
        by_scene.setdefault(s.workload_name, set()).add(s.seed)
    assert all(len(v) == 1 for v in by_scene.values())
    assert all(s.options["max_chunks"] == 38 for s in own)
    seed0 = [s for s in specs if s.seed == 0]
    full_length = [s for s in seed0 if "max_chunks" not in s.options]
    assert len(full_length) == 20 and {s.policy_tag for s in full_length} == {"coverage-k14-per_sceneTrue-sink1-spreadgap-window2"}
    assert {(s.policy_tag, s.workload_name) for s in seed0 if s not in full_length} == {
        ("sink_window-sink1-window16", "rq2_loop_5"), ("sink_window-sink1-window16", "rq2_loop_72"), ("full", "rq2_loop_5")}


def test_rq3_lingbot17_split_experiment():
    # RQ3 stage 21: the window / k split on stage 20's scenes and seeds; its runs are the reference and the other arms
    specs = expand_experiment(CONFIG_ROOT / "experiments" / "rq3_lingbot17_split.yaml")
    stage20 = expand_experiment(CONFIG_ROOT / "experiments" / "rq3_lingbot17.yaml")
    own20 = {(s.workload_name, s.seed) for s in filter_specs(stage20, ["policy=full"]) if s.seed != 0}
    assert len(specs) == 82 and all(s.options == {"max_chunks": 38} for s in specs)
    for tag in ("coverage-k12-per_sceneTrue-sink1-spreadgap-window4", "coverage-k8-per_sceneTrue-sink1-spreadgap-window8"):
        g = filter_specs(specs, [f"policy={tag}"])
        assert len(g) == 40 and {(s.workload_name, s.seed) for s in g} == own20
    rep = filter_specs(specs, ["policy=coverage-k14-per_sceneTrue-sink1-spreadgap-window2"])
    assert len(rep) == 2 and {(s.workload_name, s.seed) for s in rep} <= own20
    assert len({s.workload_name[:8] for s in rep}) == 2        # a loop and an out-and-back scene


def test_rq3_lingbot61_experiment():
    # RQ3 stage 23: stage 20's scenes and seeds, 61 chunks, `full` streamed from host memory (its arms stay below gpu_chunks)
    specs = expand_experiment(CONFIG_ROOT / "experiments" / "rq3_lingbot61.yaml")
    own20 = {(s.workload_name, s.seed) for s in filter_specs(expand_experiment(CONFIG_ROOT / "experiments" / "rq3_lingbot17.yaml"),
                                                             ["policy=full"]) if s.seed != 0}
    assert len(specs) == 200 and all(s.options == {"max_chunks": 61} and s.model["host_kv"] == {"gpu_chunks": 28} for s in specs)
    tags = {s.policy_tag for s in specs}
    assert len(tags) == 5 and {"full", "sink_window-sink1-window16"} <= tags
    for tag in tags:
        g = filter_specs(specs, [f"policy={tag}"])
        assert {(s.workload_name, s.seed) for s in g} == own20 and len(g) == 40
    for i in range(8):     # every shard has as many of the slow `full` runs
        assert sum(s.policy_tag == "full" for s in specs[i::8]) == 5


def test_rq3_lingbot9_experiment():
    # RQ3 stage 24: LingBot at 9, stage 23's scenes and seeds, 61 chunks, plain lingbot (no host_kv), plus the sw9 seed-0 regression
    specs = expand_experiment(CONFIG_ROOT / "experiments" / "rq3_lingbot9.yaml")
    assert len(specs) == 162 and len({s.run_id for s in specs}) == 162
    assert all(s.options == {"max_chunks": 61} and "host_kv" not in s.model for s in specs)
    stage23 = expand_experiment(CONFIG_ROOT / "experiments" / "rq3_lingbot61.yaml")
    own23 = {(s.workload_name, s.seed) for s in filter_specs(stage23, ["policy=full"])}
    sw9 = "sink_window-sink1-window8"
    tags = {s.policy_tag for s in specs}
    assert tags == {sw9, *(f"coverage-k{k}-per_sceneTrue-sink1-spreadgap-window{8 - k}" for k in (6, 4, 2))}
    own = [s for s in specs if s.seed != 0]
    for tag in tags:
        g = filter_specs(own, [f"policy={tag}"])
        assert {(s.workload_name, s.seed) for s in g} == own23 and len(g) == 40
    reg = [s for s in specs if s.seed == 0]
    assert {(s.policy_tag, s.workload_name) for s in reg} == {(sw9, "rq2_loop_5"), (sw9, "rq2_loop_72")}
    for i in range(8):     # shards hold about as many runs
        assert len(specs[i::8]) in (20, 21)


def test_rq3_lingbot33_experiment():
    # RQ3 stage 25: LingBot at 33, stage 23's scenes and seeds, 61 chunks, plain lingbot (no host_kv), plus the sw33 seed-0 regression
    specs = expand_experiment(CONFIG_ROOT / "experiments" / "rq3_lingbot33.yaml")
    assert len(specs) == 162 and len({s.run_id for s in specs}) == 162
    assert all(s.options == {"max_chunks": 61} and "host_kv" not in s.model for s in specs)
    stage23 = expand_experiment(CONFIG_ROOT / "experiments" / "rq3_lingbot61.yaml")
    own23 = {(s.workload_name, s.seed) for s in filter_specs(stage23, ["policy=full"])}
    sw33 = "sink_window-sink1-window32"
    tags = {s.policy_tag for s in specs}
    assert tags == {sw33, *(f"coverage-k{32 - w}-per_sceneTrue-sink1-spreadgap-window{w}" for w in (2, 16, 28))}
    own = [s for s in specs if s.seed != 0]
    for tag in tags:
        g = filter_specs(own, [f"policy={tag}"])
        assert {(s.workload_name, s.seed) for s in g} == own23 and len(g) == 40
    reg = [s for s in specs if s.seed == 0]
    assert {(s.policy_tag, s.workload_name) for s in reg} == {(sw33, "rq2_loop_5"), (sw33, "rq2_loop_72")}
    for i in range(8):     # shards hold about as many runs
        assert len(specs[i::8]) in (20, 21)


def test_rq3_lingbot33_held_experiments():
    # RQ3 stage 26: new sessions (stage 23's scenes, seed + 40), their own 61-chunk `full` (host_kv) and four arms at 33 (plain lingbot)
    full = expand_experiment(CONFIG_ROOT / "experiments" / "rq3_lingbot61_held.yaml")
    arms = expand_experiment(CONFIG_ROOT / "experiments" / "rq3_lingbot33_held.yaml")
    stage23 = expand_experiment(CONFIG_ROOT / "experiments" / "rq3_lingbot61.yaml")
    own23 = {s.workload_name: s.seed for s in filter_specs(stage23, ["policy=full"])}
    held = {(w, s + 40) for w, s in own23.items()}
    assert len(full) == 41 and all(s.policy_tag == "full" and s.model["host_kv"] == {"gpu_chunks": 28} for s in full)
    assert {(s.workload_name, s.seed) for s in full} == held | {("rq2_loop_5", 1)}
    assert len(arms) == 160 and len({s.run_id for s in arms}) == 160
    assert all(s.options == {"max_chunks": 61} and "host_kv" not in s.model for s in arms)
    assert all(s.options == {"max_chunks": 61} for s in full)
    tags = {s.policy_tag for s in arms}
    assert tags == {"sink_window-sink1-window32", "coverage-k30-per_sceneTrue-sink1-spreadgap-window2",
                    "coverage-k16-per_sceneTrue-sink1-spreadgap-window16", "coverage-k30-sink1-spreadgap-window2"}
    for tag in tags:
        assert {(s.workload_name, s.seed) for s in filter_specs(arms, [f"policy={tag}"])} == held
    assert not held & {(w, s) for w, s in own23.items()}          # new sessions
    for i in range(8):     # shards hold as many runs
        assert len(arms[i::8]) == 20


def test_seeds_may_map_workloads_to_seeds(tmp_path):
    exp = tmp_path / "e.yaml"
    exp.write_text("name: e\nmodels: [lingbot]\nworkloads: [rq2_loop_5, rq2_loop_72]\npolicies:\n"
                   "  - {name: full, max_chunks: 3, seeds: {rq2_loop_5: [4, 5]}}\n  - {name: full}\n")
    specs = expand_experiment(exp)
    assert [(s.workload_name, s.seed, s.options) for s in specs] == [
        ("rq2_loop_5", 4, {"max_chunks": 3}), ("rq2_loop_5", 5, {"max_chunks": 3}),
        ("rq2_loop_5", 0, {}), ("rq2_loop_72", 0, {})]
