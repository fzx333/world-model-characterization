"""Base workloads from LingBot's own examples (third_party/lingbot-world/examples/<id>/).

An example is a start image, a prompt and a per-video-frame camera path (poses.npy +
intrinsics.npy). The base carries the path as `meta.camera_dir`, which LingBot's adapter
uses instead of the canonical actions; `builders.upstream_camera` turns it into a session.
"""

from __future__ import annotations

from wmh.config import PROJECT_ROOT
from wmh.workloads.schema import Workload

EXAMPLES = PROJECT_ROOT / "third_party" / "lingbot-world" / "examples"

# Examples without a prompt.txt: prompts from upstream's run_fast.sh (03, 04 are the
# examples it runs with the Fast checkpoint).
PROMPTS = {
    "03": "A serene lakeside scene with a lone tree standing in calm water, surrounded by distant snow-capped mountains under a bright blue sky with drifting white clouds — gentle ripples reflect the tree and sky, creating a tranquil, meditative atmosphere.",
    "04": "A sweeping cinematic journey along the Great Wall of China, winding through golden autumn hills under a brilliant blue sky — stone pathways stretch into the distance, watchtowers stand sentinel, and vibrant foliage blankets the mountainsides as the camera glides smoothly forward, capturing the grandeur and timeless majesty of this ancient wonder.",
}


def load_example(example: str) -> Workload:
    d = EXAMPLES / example
    prompt_file = d / "prompt.txt"
    prompt = prompt_file.read_text().strip() if prompt_file.exists() else PROMPTS[example]
    rel = d.relative_to(PROJECT_ROOT)
    return Workload(name=f"upstream_{example}", source=f"lingbot-world examples/{example}",
                    init_image=str(rel / "image.jpg"), prompt=prompt, chunk_actions=[],
                    meta={"camera_dir": str(rel)})
