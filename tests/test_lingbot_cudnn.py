"""Does memory pressure change LingBot's VAE output, and does the change outlive the pressure? (RQ3 plan (b), the
near-OOM pitfall of stage 23: docs/results/rq3.md, "After stage 26".)

Hypothesis: when a cuDNN plan's workspace can't be allocated, PyTorch tries the next plan and caches the one that ran
for the process, so after a near-OOM the VAE's convolutions run with another algorithm (other numerics) from then on,
also once memory is free again; a different encoding of the conditioning changes the whole next session from chunk 0.

VAE only (no 14B DiT), with the adapter's own encode / decode code (`LingBotAdapter._encode_condition` / `_decode`, on
a stand-in object): one probe = encode rq2_loop_5's conditioning for the first `CUDNN_TEST_CHUNKS` chunks (default 4:
every conv shape of a 61-chunk session, the encoder is causal) + decode a fixed latent (the reference run's) chunk by
chunk with the causal feature cache, frames converted to uint8 as the adapter does. In one process:
reference probe -> for each free-memory level F (plan grid 16..0.5 GiB plus a finer grid around the probe's own peak,
where workspaces fail but activations still fit): a filler leaves F GiB free, probe (`under`), free the filler +
empty_cache, probe again (`after`). A fresh process repeats the levels where the output changed, under or after (control: cold plans
under the same pressure) and, with no filler, must reproduce the reference (cross-process determinism).
The CUDA kernels each probe launched (torch.profiler) are compared with the reference's: another conv kernel = another
cuDNN engine.

What the pipeline needs (asserted): under pressure, the reference output or a clean OOM; after release, the reference.
If the hypothesis holds, `test_no_silent_change_under_memory_pressure` fails, and the report says whether the change
persisted after release and whether the kernels changed. If nothing changes at any level, the VAE is not the cause
(next suspects: the DiT's own convolutions (patch embedding) or the text encoder).

GPU, wm-lingbot-b200 (B200; same allocator settings as the runs: gpu_cmd.sbatch sets expandable_segments):
    sbatch --partition=gpu-b200 --gres=gpu:b200:1 --account=lavalab --mem=64G --export=ALL,ENV=wm-lingbot-b200 \
        scripts/slurm/gpu_cmd.sbatch pytest -q -s tests/test_lingbot_cudnn.py
Report: logs/lingbot_cudnn_<job id or pid>.json. cuDNN's own engine log, if wanted (large): CUDNN_LOGLEVEL_DBG=3
CUDNN_LOGDEST_DBG=<file> in the job's environment (cuDNN 9).
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

pytest.importorskip("easydict")   # upstream's config; only in the LingBot env
torch = pytest.importorskip("torch")
pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")

ROOT = Path(__file__).resolve().parents[1]
WORKLOAD = "rq2_loop_5"
N_CHUNKS = int(os.environ.get("CUDNN_TEST_CHUNKS", "4"))
PLAN_GRID_GIB = (16, 8, 4, 2, 1, 0.5)
NEAR_PEAK_GIB = (1, 0.5, 0.25, 0.125, 0, -0.125, -0.25, -0.5)   # added to the probe's peak (activations + workspaces)
MAX_CONTROLS = 3
GIB = 2 ** 30


class Probe:
    """The VAE and one rq2_loop_5 conditioning, run through the adapter's encode / decode methods."""

    def __init__(self):
        import numpy as np
        import torchvision.transforms.functional as TF
        import yaml
        from PIL import Image

        from wmh.adapters import lingbot as lb
        from wmh.config import workload_path
        from wmh.workloads.schema import Workload
        from wan.modules.vae2_1 import Wan2_1_VAE

        self.lb = lb
        model_cfg = yaml.safe_load((ROOT / "configs/models/lingbot.yaml").read_text())
        wan_cfg = lb.WAN_CONFIGS["i2v-A14B"]
        dev = torch.device("cuda")
        vae = Wan2_1_VAE(vae_pth=str(ROOT / model_cfg["ckpt"] / wan_cfg.vae_checkpoint), device=dev)   # as WanI2VFast

        # As LingBotAdapter.reset(): image, latent size.
        wl = Workload.load(workload_path(WORKLOAD))
        img = Image.open(ROOT / wl.init_image).convert("RGB")
        img = TF.to_tensor(img).sub_(0.5).div_(0.5).to(dev)
        h, w = img.shape[1:]
        max_area = lb.MAX_AREA_CONFIGS[model_cfg.get("size", "480*832")]
        vs, ps = wan_cfg.vae_stride, wan_cfg.patch_size
        lat_h = round(np.sqrt(max_area * h / w) // vs[1] // ps[1] * ps[1])
        lat_w = round(np.sqrt(max_area * w / h) // vs[2] // ps[2] * ps[2])
        self.stub = SimpleNamespace(pipe=SimpleNamespace(vae=vae), device=dev, _hw=(lat_h * vs[1], lat_w * vs[2]),
                                    _lat_hw=(lat_h, lat_w))
        self.img = img
        self.lat_f = N_CHUNKS * lb.CHUNK_LATENTS
        self.F = (self.lat_f - 1) * 4 + 1
        self.z_fixed = None      # decode input: the reference run's latents, so decode is checked apart from encode

    def run(self) -> dict:
        """One probe: {"y": conditioning [20, lat_f, h, w] (cpu), "frames": uint8 [T, H, W, 3] (cpu), "kernels": {name: n}}."""
        from torch.profiler import ProfilerActivity, profile

        lb, s = self.lb, self.stub
        with profile(activities=[ProfilerActivity.CUDA]) as prof:
            y = lb.LingBotAdapter._encode_condition(s, self.img, self.F, self.lat_f)   # ends with clear_cache()
            z = y[4:] if self.z_fixed is None else self.z_fixed.to(y.device)
            frames = []
            with torch.no_grad():
                for c in range(N_CHUNKS):
                    video = lb.LingBotAdapter._decode(s, z[:, c * lb.CHUNK_LATENTS:(c + 1) * lb.CHUNK_LATENTS])
                    frames.append(((video + 1) / 2 * 255).to(torch.uint8).permute(1, 2, 3, 0).cpu())
            torch.cuda.synchronize()
        kernels = {}
        for e in prof.events():
            if e.device_type == torch.autograd.DeviceType.CUDA:
                kernels[e.name] = kernels.get(e.name, 0) + 1
        if self.z_fixed is None:
            self.z_fixed = y[4:].cpu()
        return {"y": y.cpu(), "frames": torch.cat(frames), "kernels": kernels}


def _sha(t) -> str:
    return hashlib.sha256(t.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()[:16]


def compare(ref: dict, out: dict) -> dict:
    """same / differs (+ how much, and which kernels appeared / disappeared)."""
    y_same, f_same = torch.equal(ref["y"], out["y"]), torch.equal(ref["frames"], out["frames"])
    d = {"same": y_same and f_same, "y_same": y_same, "frames_same": f_same,
         "y_sha": _sha(out["y"]), "frames_sha": _sha(out["frames"])}
    if not y_same:
        d["y_max_abs"] = float((ref["y"] - out["y"]).abs().max())
    if not f_same:
        diff = (ref["frames"].int() - out["frames"].int()).abs()
        d["frames_px_frac"] = float((diff.amax(-1) > 0).float().mean())
        d["frames_max_level"] = int(diff.max())
    rk, ok = set(ref["kernels"]), set(out["kernels"])
    d["kernels_same"] = rk == ok
    if rk != ok:
        d["kernels_new"], d["kernels_gone"] = sorted(ok - rk), sorted(rk - ok)
    return d


def _filler(free_gib: float):
    """Allocate all device memory but `free_gib`; returns (tensor or None, GiB actually free)."""
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    free, _ = torch.cuda.mem_get_info()
    n = free - int(free_gib * GIB)
    t = torch.empty(n, dtype=torch.uint8, device="cuda") if n > 0 else None
    return t, torch.cuda.mem_get_info()[0] / GIB


def _probe_under(probe: Probe, ref: dict, free_gib: float) -> dict:
    filler, actual = _filler(free_gib)
    res = {"free_gib": free_gib, "free_actual_gib": round(actual, 3)}
    try:
        res["under"] = compare(ref, probe.run())
    except torch.cuda.OutOfMemoryError:
        res["under"] = "oom"
    del filler                      # the only reference: the memory goes back to the allocator, then to the device
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    res["after"] = compare(ref, probe.run())
    return res


@pytest.fixture(scope="module")
def probe():
    return Probe()


@pytest.fixture(scope="module")
def reference(probe):
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    ref = probe.run()
    ref["peak_gib"] = (torch.cuda.max_memory_allocated() - base) / GIB
    return ref


@pytest.fixture(scope="module")
def report(probe, reference, tmp_path_factory):
    """The sweep, the fresh-process controls, written to logs/lingbot_cudnn_<id>.json."""
    peak = reference["peak_gib"]
    levels = sorted({*PLAN_GRID_GIB, *(round(peak + d, 3) for d in NEAR_PEAK_GIB if peak + d > 0)}, reverse=True)
    sweep = [_probe_under(probe, reference, f) for f in levels]
    for r in sweep:
        print(f"free {r['free_gib']:7.3f} GiB  under: {_short(r['under'])}  after: {_short(r['after'])}", flush=True)

    ref_file = tmp_path_factory.mktemp("cudnn") / "ref.pt"
    torch.save({k: reference[k] for k in ("y", "frames", "kernels")} | {"z_fixed": probe.z_fixed}, ref_file)
    # Controls where the output changed under pressure or after it (an OOM under pressure, then another output).
    changed = [r["free_gib"] for r in sweep
               if (isinstance(r["under"], dict) and not r["under"]["same"]) or not r["after"]["same"]]
    controls = [_control(ref_file, None)] + [_control(ref_file, f) for f in changed[:MAX_CONTROLS]]
    for c in controls:
        print(f"fresh process, free {c['free_gib']}: under: {_short(c.get('under'))}  after: {_short(c['after'])}",
              flush=True)

    rep = {"workload": WORKLOAD, "chunks": N_CHUNKS, "peak_gib": round(peak, 3), "gpu": torch.cuda.get_device_name(),
           "torch": torch.__version__, "cudnn": torch.backends.cudnn.version(),
           "alloc_conf": os.environ.get("PYTORCH_CUDA_ALLOC_CONF"),
           "ref": {"y_sha": _sha(reference["y"]), "frames_sha": _sha(reference["frames"]),
                   "kernels": reference["kernels"]},
           "sweep": sweep, "controls": controls}
    out = ROOT / "logs" / f"lingbot_cudnn_{os.environ.get('SLURM_JOB_ID', os.getpid())}.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(rep, indent=1))
    print(f"report: {out}", flush=True)
    return rep


def _short(d) -> str:
    if d is None or d == "oom":
        return str(d)
    if d["same"]:
        return "same" + ("" if d["kernels_same"] else " (other kernels)")
    parts = []
    if not d["y_same"]:
        parts.append(f"y max {d['y_max_abs']:.2e}")
    if not d["frames_same"]:
        parts.append(f"frames {d['frames_px_frac']:.2%} px, max {d['frames_max_level']}")
    return "DIFFERS " + ", ".join(parts) + ("" if d["kernels_same"] else f", +{len(d['kernels_new'])} kernels")


def _control(ref_file: Path, free_gib: float | None) -> dict:
    """The probe in a fresh process: under `free_gib` GiB free (None: no filler), then after release."""
    cmd = [sys.executable, __file__, "--control", str(ref_file)] + ([] if free_gib is None else [str(free_gib)])
    out = subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT, env=os.environ.copy())
    if out.returncode != 0:
        raise RuntimeError(f"control process failed:\n{out.stderr[-4000:]}")
    return json.loads(out.stdout.strip().splitlines()[-1])


def _control_main(ref_file: str, free_gib: str | None) -> None:
    ref = torch.load(ref_file)
    probe = Probe()
    probe.z_fixed = ref["z_fixed"]
    if free_gib is None:
        res = {"free_gib": None, "after": compare(ref, probe.run())}
    else:
        res = _probe_under(probe, ref, float(free_gib))
    print(json.dumps(res))


# ---------------------------------------------------------------- tests

def test_probe_is_deterministic_without_pressure(probe, reference):
    again = probe.run()
    d = compare(reference, again)
    assert d["same"], f"the VAE isn't reproducible even without memory pressure: {d}"


def test_fresh_process_reproduces_reference(report):
    c = report["controls"][0]
    assert c["free_gib"] is None and c["after"]["same"], f"a fresh process doesn't reproduce the reference: {c}"


def test_no_silent_change_under_memory_pressure(report):
    """What the runs need: the reference or a clean OOM under pressure, the reference again after release."""
    bad = [r for r in report["sweep"]
           if (isinstance(r["under"], dict) and not r["under"]["same"]) or not r["after"]["same"]]
    assert not bad, (
        f"memory pressure changed the VAE output at {[r['free_gib'] for r in bad]} GiB free; still changed after "
        f"release at {[r['free_gib'] for r in bad if not r['after']['same']]}; other kernels after release at "
        f"{[r['free_gib'] for r in bad if not r['after']['kernels_same']]}: "
        f"{sorted({k[:60] for r in bad for k in r['after'].get('kernels_new', [])})} (full report in logs/)")


if __name__ == "__main__":
    if len(sys.argv) >= 3 and sys.argv[1] == "--control":
        _control_main(sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else None)
