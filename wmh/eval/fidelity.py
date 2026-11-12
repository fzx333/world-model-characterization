"""Fidelity to a reference session (RQ3 phase B): how close a run stays, chunk by chunk, to the
same session generated with (as close as fits to) full history.

Runs in the eval env (torch + lpips, imported lazily). The reference is the run with the same
model, workload and seed (by default) under a reference policy, in a reference experiment root;
with the same seed both draw the same noise, so every difference comes from the retained context.
Each chunk compares the two runs' saved last frames (`keyframes/chunk<idx>.png`, lossless; loops
save one for every chunk), on the chunks both runs have.

eval.json: `fidelity = {"<ref run, relative to the runs dir>": {"lpips": {"<c>": v}, "psnr": {"<c>": dB}}}`,
one entry per reference, so a run can carry several (e.g. the same-seed reference and, for the
ceiling, a different seed's).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from wmh.core.media import keyframe_path

# Phase B references: the most history each model fits on the 61-chunk loops (LingBot `full` OOMs at 38).
REF_POLICY = {"lingbot": "sink_window-sink1-window32", "matrixgame": "full"}


def reference_run(run: Path, model: str, workload: str, seed: int, ref_root: Path,
                  ref_policy: dict[str, str] = REF_POLICY, ref_seed: int | None = None) -> Path | None:
    """The finished clean reference run for `run`, or None (no reference policy for this model,
    not finished, or `run` is the reference itself)."""
    tag = ref_policy.get(model)
    if tag is None:
        return None
    ref = Path(ref_root) / model / workload / tag / f"clean-seed{seed if ref_seed is None else ref_seed}"
    if not (ref / "DONE").exists() or ref.resolve() == Path(run).resolve():
        return None
    return ref


def ref_key(ref: Path) -> str:
    """`<experiment>/<model>/<workload>/<policy>/<mode-seed>`: the reference's last five path parts."""
    return "/".join(Path(ref).resolve().parts[-5:])


def _chunks(kf: Path) -> set[int]:
    return {int(p.stem.removeprefix("chunk")) for p in Path(kf).glob("chunk*.png")}


def _psnr(a: np.ndarray, b: np.ndarray) -> float:
    mse = float(np.mean((a.astype(np.float64) - b) ** 2))
    return float("inf") if mse == 0 else 10 * np.log10(255.0 ** 2 / mse)


def score_run(run_dir: Path, ref_dir: Path, net: str = "alex", batch_size: int = 32) -> dict:
    """{"lpips": {"<c>": v}, "psnr": {"<c>": dB}} over the chunks both runs saved (inf = identical)."""
    import imageio.v3 as iio
    import lpips
    import torch

    kf, kf_ref = Path(run_dir) / "keyframes", Path(ref_dir) / "keyframes"
    chunks = sorted(_chunks(kf) & _chunks(kf_ref))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = lpips.LPIPS(net=net, verbose=False).to(device).eval()
    read = lambda d, c: np.asarray(iio.imread(keyframe_path(d, c)))[..., :3]
    to_t = lambda a: torch.from_numpy(a).permute(2, 0, 1).float() / 127.5 - 1    # [-1, 1]

    lp, ps = {}, {}
    with torch.no_grad():
        for i in range(0, len(chunks), batch_size):
            batch = chunks[i:i + batch_size]
            a, b = [read(kf, c) for c in batch], [read(kf_ref, c) for c in batch]
            d = model(torch.stack([to_t(x) for x in a]).to(device), torch.stack([to_t(x) for x in b]).to(device))
            for c, v, x, y in zip(batch, d.flatten().cpu().tolist(), a, b):
                lp[str(c)], ps[str(c)] = v, _psnr(x, y)
    return {"lpips": lp, "psnr": ps}
