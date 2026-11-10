"""Attention-mass capture (RQ3) on a real model: checks the adapter's key layout and the sampled
softmax against the model's own attention kernel, and that capture does not change the output.

GPU only, inside the model env (skipped elsewhere):
    sbatch --export=ALL,ENV=wm-lingbot-b200 scripts/slurm/gpu_cmd.sbatch pytest -q -s tests/test_attn_mass_gpu.py
    WMH_MASS_MODEL=matrixgame ... (env wm-matrixgame)

Runs upstream-example-style sessions under `sink_window` (so eviction is exercised; HY-World
ignores the policy and uses its own retrieval), once with capture + verify and once without.
"""

import os

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")

from wmh.config import PROJECT_ROOT, resolve  # noqa: E402

MODEL = os.environ.get("WMH_MASS_MODEL", "lingbot")
N_CHUNKS = int(os.environ.get("WMH_MASS_CHUNKS", 7))
SEED = 0
IMAGE = PROJECT_ROOT / "third_party" / "lingbot-world" / "examples" / "03" / "image.jpg"
PROMPT = "A serene lakeside scene with a lone tree standing in calm water under a bright blue sky."
ACTIONS = [{}] + [{"move": "forward"}] * 2 + [{"yaw": 15.0}] * 2 + [{"move": "forward"}] * (N_CHUNKS - 5)


@pytest.fixture(scope="module")
def adapter():
    from wmh.adapters import make_adapter

    a = make_adapter(resolve("models", MODEL))
    a.load()
    yield a
    a.close()


def _session(adapter, capture: bool):
    from wmh.core.attn_hooks import AttentionHooks
    from wmh.core.timing import ChunkTimer
    from wmh.policies import build_policy
    from wmh.workloads.schema import Workload

    wl = Workload(name="mass_check", source="test", init_image=str(IMAGE), prompt=PROMPT,
                  chunk_actions=ACTIONS[:N_CHUNKS])
    policy = build_policy({"name": "sink_window", "sink": 1, "window": 2})
    adapter.reset(wl, SEED)
    if adapter.context_in_step:
        adapter.set_context_policy(None)
    timer = ChunkTimer(adapter.phases())
    hooks = AttentionHooks(adapter.attention_modules(), timer, capture_mass=capture,
                           key_layout=adapter.attention_key_layout,
                           mass_options={"heads": 8, "queries": 64, "verify": True})
    hooks.install()
    frames, masses, ctxs, ms = [], [], [], []
    try:
        for i, actions in enumerate(wl.chunk_actions):
            cached = adapter.cached_chunks()
            keep = [c.idx for c in cached]
            hooks.reset()
            with timer.chunk():
                if not adapter.context_in_step:
                    keep = policy.select(cached, i)
                    adapter.apply_policy(keep)
                out = adapter.step(actions, timer)
            ms.append(timer.results()[0])
            if out.ctx is not None:
                keep = [c.idx for c in out.ctx]
            frames.append(out.frames)
            masses.append(hooks.attention_mass_by_chunk())
            ctxs.append(keep)
    finally:
        hooks.remove()
    print(f"capture={capture}: chunk ms {[round(x) for x in ms]}")
    return np.concatenate(frames), masses, ctxs


def test_mass_capture(adapter):
    ref, _, _ = _session(adapter, capture=False)
    frames, masses, ctxs = _session(adapter, capture=True)
    assert np.array_equal(frames, ref), "attention-mass capture changed the generated frames"

    n_layers = len(adapter.attention_modules())
    for i, (res, ctx) in enumerate(zip(masses, ctxs)):
        print(f"chunk {i}: ctx {ctx} verify_err {res['verify_err']:.2e} calls {res['calls']}")
        for phase, table in res["mean"].items():
            print(f"  {phase}: " + "  ".join(f"{lab}:{m:.3f}" for lab, m in table.items()))
    for i, (res, ctx) in enumerate(zip(masses, ctxs)):
        assert res["verify_err"] < 0.01
        den = res["by_layer"]["denoise"]
        assert set(den) - {-1} == set(ctx) | {i}   # every context chunk + the chunk itself
        for layer in range(n_layers):
            assert sum(den[lab][layer] for lab in den) == pytest.approx(1, abs=2e-3)
