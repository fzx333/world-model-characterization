"""RQ3 (a) step A1: checks of the WBench tier-1 scorer before the main set (A2) is scored. `docs/results/rq3.md`, "Step A1".

    # CPU (wm-wbench): C3 on two arms matched by (workload, seed); A2 gate
    python scripts/rq3/wbench_a1.py prefix rq3_lingbot61/lingbot/full rq3_lingbot61/lingbot/sink_window-sink1-window16 --out logs/wbench_a2/prefix_17.json
    # GPU (wm-wbench): score fixed videos under several (window, stride) variants, time them, save terms
    python scripts/rq3/wbench_a1.py timing logs/wbench_a1/a100 [--variants L-all L-all-again ...]
    # CPU (wm-wbench, needs cv2): C1 determinism, C2 derivation, C3 identical prefixes -> logs/wbench_a1/checks.json
    python scripts/rq3/wbench_a1.py check logs/wbench_a1

None of the videos timed here is in the A2 set (A2: LingBot stages 23/24/26 `full`, 1+2+k, `sink_window`; Matrix-Game
`rq3_retention*` seed 0). Outputs go to the given directory, never into a run's eval.json. The gate set (`rq2_sweep`)
is scored by `evaluate.py --scorers wbench --shard` and read by `analysis/rq3_quality.py`.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from wmh.config import PROJECT_ROOT  # noqa: E402
from wmh.eval import wbench_metrics as wb  # noqa: E402

RUNS = PROJECT_ROOT / "runs"
# LingBot: the A0 smoke video (stage 26's 1+16+16, not an A2 arm), 61 chunks, 16 fps.
L_RUN = RUNS / "rq3_lingbot33_held/lingbot/rq2_loop_102/coverage-k16-per_sceneTrue-sink1-spreadgap-window16/clean-seed58"
L_SMOKE = Path("/scratch/fjy3ws/wbench_smoke/"
               "runs__rq3_lingbot33_held__lingbot__rq2_loop_102__coverage-k16-per_sceneTrue-sink1-spreadgap-window16__clean-seed58.json")
# Matrix-Game: an out-and-back `native` (241 chunks, 12 fps) and a loop `sink_window` 1+8 from rq2_sweep (not in A2).
M_OAB = RUNS / "rq2_sweep/matrixgame/rq2_oab_83/native/clean-seed0"
M_LOOP = RUNS / "rq2_sweep/matrixgame/rq2_loop_5/sink_window-sink1-window8/clean-seed0"

# name -> (run, chunks "A-B" or None, stride, whole_video)
VARIANTS = {
    "L-all": (L_RUN, None, 1, True),
    "L-all-again": (L_RUN, None, 1, True),          # C1: same process, same video
    "L-W-s1": (L_RUN, "38-60", 1, False),            # A2's LingBot window W
    "L-W-s2": (L_RUN, "38-60", 2, False),
    "L-E-s2": (L_RUN, "10-29", 2, False),            # stage 24's early window E
    "L-W-s4": (L_RUN, "38-60", 4, False),
    "M-oab-all": (M_OAB, None, 1, False),
    "M-oab-R-s1": (M_OAB, "141-239", 1, False),      # the return leg (Matrix-Game stages 11+; chunk 140 left out)
    "M-oab-R-s2": (M_OAB, "141-239", 2, False),
    "M-loop-all": (M_LOOP, None, 1, False),
    "M-loop-W-s1": (M_LOOP, "45-60", 1, False),      # Matrix-Game's loop decision window
    "M-loop-W-s2": (M_LOOP, "45-60", 2, False),
}
DEFAULT = list(VARIANTS)


def parse_chunks(spec):
    if spec is None:
        return None
    a, _, b = spec.partition("-")
    return set(range(int(a), int(b or a) + 1))


def _patch_terms_to(out: Path):
    """Make score_run write each variant's terms to `out/<variant>.npz` instead of the run directory."""
    orig = wb.save_terms_npz
    state = {"name": None}

    def save(path, terms):
        orig(out / f"{state['name']}.npz", terms)

    return state, save, orig


def timing(out: Path, names: list[str]) -> None:
    import torch

    out.mkdir(parents=True, exist_ok=True)
    state, save, orig = _patch_terms_to(out)
    wb.save_terms_npz = save
    rows = {}
    try:
        for name in names:
            run, chunks, stride, whole = VARIANTS[name]
            state["name"] = name
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            t = time.perf_counter()
            res = wb.score_run(run, chunks=parse_chunks(chunks), stride=stride, whole_video=whole, save_terms=True)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            wall = time.perf_counter() - t
            rows[name] = {"run": str(run.relative_to(PROJECT_ROOT)), "chunks": chunks, "stride": stride,
                          "whole_video": whole, "wall_s": wall, "n_frames": res["meta"]["n_frames"],
                          "time_s": res["meta"]["time_s"], "gpu": res["meta"]["gpu"]}
            (out / f"{name}.json").write_text(json.dumps(res, indent=1))
            (out / "timing.json").write_text(json.dumps(rows, indent=1))
            print(name, f"wall {wall:.1f} s", {k: round(v, 1) for k, v in res["meta"]["time_s"].items()}, flush=True)
    finally:
        wb.save_terms_npz = orig


# ---------------------------------------------------------------- checks (CPU)

def _max_chunk_diff(a: dict, b: dict, metrics=None) -> tuple[float, str | None]:
    """Largest |a - b| over the per-chunk values both have."""
    worst, where = 0.0, None
    for m in metrics or sorted(set(a) & set(b)):
        if m == "n_anchors":
            continue
        for c in set(a[m]) & set(b[m]):
            d = abs(a[m][c] - b[m][c])
            if d > worst:
                worst, where = d, f"{m}[{c}]"
    return worst, where


def first_eviction(run: Path) -> int | None:
    """First chunk generated with fewer past chunks than exist (ctx_chunks_attended < chunk index)."""
    with open(run / "trace.jsonl") as f:
        for line in f:
            r = json.loads(line)
            if r["ctx_chunks_attended"] < r["chunk_idx"]:
                return r["chunk_idx"]
    return None


def first_decoded_difference(a: Path, b: Path) -> tuple[int | None, int]:
    """(first frame index whose decoded pixels differ between the two videos, max |diff| on that frame)."""
    import cv2

    ca, cb = cv2.VideoCapture(str(a / "video.mp4")), cv2.VideoCapture(str(b / "video.mp4"))
    i = 0
    try:
        while True:
            oa, fa = ca.read()
            ob, fb = cb.read()
            if not (oa and ob):
                return None, 0
            if not np.array_equal(fa, fb):
                return i, int(np.abs(fa.astype(int) - fb).max())
            i += 1
    finally:
        ca.release()
        cb.release()


TOL = 1e-12


def prefix_check(a: Path, b: Path) -> dict:
    """Two arms of one session: generated frames are identical up to the first eviction of either arm. Compare
    terms anchor by anchor; every term whose frames all precede the first differing *decoded* frame must be equal."""
    ta, tb = wb.load_terms(a), wb.load_terms(b)
    ft = wb.read_frames_total(a)
    fe = [e for e in (first_eviction(a), first_eviction(b)) if e is not None]
    e = min(fe) if fe else None
    gen_frame = ft[e - 1] if e else None                    # first frame of the first chunk that can differ
    dec_frame, dec_max = first_decoded_difference(a, b)
    steps = wb.steps(json.load(open(a / "eval.json"))["wbench"]["meta"]["fps"])
    out = {"a": str(a.relative_to(RUNS)), "b": str(b.relative_to(RUNS)), "first_eviction_chunk": e,
           "first_generated_frame": gen_frame, "first_decoded_diff_frame": dec_frame, "decoded_diff_max": dec_max,
           "lookahead_frames": None if dec_frame is None or gen_frame is None else gen_frame - dec_frame,
           "metrics": {}}
    for m in ta:
        ia, va = ta[m]
        ib, vb = tb[m]
        common, pa, pb = np.intersect1d(ia, ib, return_indices=True)
        diff = np.abs(va[pa] - vb[pb])
        # frames read by the term: anchor (latest) .. earliest; frame 0 for *_first is always before
        clean = common < (dec_frame if dec_frame is not None else np.inf)
        moved = np.nonzero(diff > 0)[0]
        out["metrics"][m] = {
            "max_diff_before_decoded_diff": float(diff[clean].max()) if clean.any() else None,
            "first_diff_anchor": int(common[moved[0]]) if len(moved) else None,
            "n_clean_anchors": int(clean.sum())}
    # 1e-12: `*_first` terms are a matrix-vector product over all decoded frames, so a video of another length sums in
    # another order (float64 rounding, ~1e-16); anything real is many orders larger.
    out["ok"] = all(v["max_diff_before_decoded_diff"] is None or v["max_diff_before_decoded_diff"] <= TOL
                    for v in out["metrics"].values())
    # Chunk level, every chunk before the first eviction: what a reader of per-chunk values sees (codec look-ahead and,
    # for Matrix-Game, decode noise between processes included).
    if e:
        pre = set(range(e))
        out["prefix_chunk_max_diff"] = _max_chunk_diff(wb.terms_to_chunks(ta, ft, pre), wb.terms_to_chunks(tb, ft, pre))
    # the chunk-level consequence: last chunk whose every term is clean
    if dec_frame is not None:
        out["last_clean_chunk"] = int(wb.chunk_of([dec_frame], ft)[0]) - 1
    return out


PREFIX_PAIRS = (   # (a, b) policy tags under rq2_sweep/<model>/<workload>/, seed 0
    ("lingbot", "sink_window-sink1-window4", "sink_window-sink1-window32"),
    ("lingbot", "full", "sink_window-sink1-window32"),
    ("matrixgame", "native", "full"),
    ("matrixgame", "sink_window-sink1-window4", "sink_window-sink1-window32"),
    ("matrixgame", "sink_window-sink1-window32", "full"),
)


def check(base: Path) -> None:
    res = {}
    a100 = base / "a100"
    # C1 within a process: the same video scored twice in one process.
    a, b = (json.loads((a100 / f"{n}.json").read_text()) for n in ("L-all", "L-all-again"))
    ta, tb = (wb.load_terms(a100 / f"{n}.npz") for n in ("L-all", "L-all-again"))
    res["C1_same_process"] = {"chunks_max_diff": _max_chunk_diff(a["chunks"], b["chunks"]),
                              "terms_identical": all(np.array_equal(ta[m][1], tb[m][1]) for m in ta),
                              "video_identical": a["video"] == b["video"]}
    # C1 across processes (A0 smoke job, A100-80GB) and across GPU types (other dirs under base).
    if L_SMOKE.exists():
        s = json.loads(L_SMOKE.read_text())
        res["C1_vs_smoke_process"] = {"chunks_max_diff": _max_chunk_diff(a["chunks"], s["chunks"]),
                                      "video_max_diff": max(abs(a["video"][k] - s["video"][k]) for k in a["video"]),
                                      "gpus": [a["meta"]["gpu"], s["meta"]["gpu"]]}
    for other in sorted(p for p in base.iterdir() if p.is_dir() and p.name != "a100"):
        if (other / "L-all.json").exists():
            o = json.loads((other / "L-all.json").read_text())
            to = wb.load_terms(other / "L-all.npz")
            res[f"C1_vs_{other.name}"] = {"gpus": [a["meta"]["gpu"], o["meta"]["gpu"]],
                                          "chunks_max_diff": _max_chunk_diff(a["chunks"], o["chunks"]),
                                          "terms_max_diff": {m: float(np.max(np.abs(ta[m][1] - to[m][1]))) for m in ta},
                                          "window_W_mean_diff": _window_diff(ta, to, wb.read_frames_total(L_RUN), "38-60")}
    # C2: windowed / strided scoring = the stride-1 whole-run terms regrouped.
    c2 = {}
    for name, (run, chunks, stride, _) in VARIANTS.items():
        whole = next(w for p, w in (("L-", "L-all"), ("M-oab-", "M-oab-all"), ("M-loop-", "M-loop-all")) if name.startswith(p))
        if name == whole or name == "L-all-again" or not (a100 / f"{name}.json").exists():
            continue
        got = json.loads((a100 / f"{name}.json").read_text())["chunks"]
        want = wb.terms_to_chunks(wb.load_terms(a100 / f"{whole}.npz"), wb.read_frames_total(run), parse_chunks(chunks), stride)
        c2[name] = {"max_diff": _max_chunk_diff(got, want), "same_keys": {m: set(got[m]) == set(want[m]) for m in got} == {m: True for m in got}}
    res["C2_derivation"] = c2
    # C3: identical prefixes, all 20 loops of the gate set.
    c3 = []
    for model, pa, pb in PREFIX_PAIRS:
        for wl in sorted((RUNS / "rq2_sweep" / model).glob("rq2_loop_*")):
            ra, rb = wl / pa / "clean-seed0", wl / pb / "clean-seed0"
            if (ra / "wbench_terms.npz").exists() and (rb / "wbench_terms.npz").exists():
                c3.append({"model": model, **prefix_check(ra, rb)})
    res["C3_prefix"] = c3
    (base / "checks.json").write_text(json.dumps(res, indent=1, default=str))
    _summary(res)


def _window_diff(ta, tb, ft, spec) -> dict:
    ga, gb = (wb.terms_to_chunks(t, ft, parse_chunks(spec)) for t in (ta, tb))
    return {m: abs(np.mean(list(ga[m].values())) - np.mean(list(gb[m].values()))) for m in ga if m != "n_anchors" and ga[m]}


def _summary(res: dict) -> None:
    for k, v in res.items():
        if k == "C3_prefix":
            print("C3 prefix pairs:", len(v))
            by = {}
            for p in v:
                key = (p["model"], p["a"].split("/")[3], p["b"].split("/")[3])
                by.setdefault(key, []).append(p)
            for key, ps in by.items():
                print(f"  {key}: ok {sum(p['ok'] for p in ps)}/{len(ps)}; eviction chunk {sorted({p['first_eviction_chunk'] for p in ps})};"
                      f" lookahead frames {sorted({p['lookahead_frames'] for p in ps})};"
                      f" decoded max diff {sorted({p['decoded_diff_max'] for p in ps})[-3:]};"
                      f" prefix chunk max diff {max(p['prefix_chunk_max_diff'][0] for p in ps):.2e}")
                bad = [p for p in ps if not p["ok"]]
                for p in bad[:2]:
                    print("    not ok:", p["a"], {m: x["max_diff_before_decoded_diff"] for m, x in p["metrics"].items()
                                                  if x["max_diff_before_decoded_diff"]})
        else:
            print(k, json.dumps(v, default=str)[:1500])


def prefix_pairs(a_spec: str, b_spec: str, out: Path) -> bool:
    """C3 on any two arms, `<root>/<model>/<policy tag>` under runs/, matched by (workload, seed): every pair must pass.
    Used as an A2 gate on LingBot's rule vs `sink_window` vs `full` pairs."""
    def runs(spec):
        root, model, tag = spec.split("/", 2)
        return {(p.parent.parent.name, p.name): p for p in (RUNS / root / model).glob(f"*/{tag}/clean-seed*")
                if (p / wb.TERMS_FILE).exists()}
    ra, rb = runs(a_spec), runs(b_spec)
    res = [prefix_check(ra[k], rb[k]) for k in sorted(set(ra) & set(rb))]
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1, default=str))
    ok = sum(r["ok"] for r in res)
    print(f"{a_spec} vs {b_spec}: {ok}/{len(res)} pairs ok; look-ahead frames "
          f"{min((r['lookahead_frames'] for r in res if r['lookahead_frames'] is not None), default=None)}-"
          f"{max((r['lookahead_frames'] for r in res if r['lookahead_frames'] is not None), default=None)}")
    return ok == len(res) and len(res) > 0


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("timing")
    t.add_argument("out", type=Path)
    t.add_argument("--variants", nargs="+", default=DEFAULT, choices=list(VARIANTS))
    c = sub.add_parser("check")
    c.add_argument("base", type=Path)
    pp = sub.add_parser("prefix")
    pp.add_argument("a", help="<root>/<model>/<policy tag>, e.g. rq3_lingbot61/lingbot/full")
    pp.add_argument("b")
    pp.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    if args.cmd == "timing":
        timing(args.out, args.variants)
    elif args.cmd == "check":
        check(args.base)
    else:
        sys.exit(0 if prefix_pairs(args.a, args.b, args.out) else 1)


if __name__ == "__main__":
    main()
