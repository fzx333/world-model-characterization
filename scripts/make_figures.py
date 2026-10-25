"""Regenerate figures from finished runs, as listed in configs/figures.yaml.

    python scripts/make_figures.py                 # rebuild whatever is out of date
    python scripts/make_figures.py --only rq1      # one entry (repeatable)
    python scripts/make_figures.py --force         # rebuild everything
    python scripts/make_figures.py --list          # show entries and whether they are stale

An entry is stale when the fingerprint of its inputs differs from the one in its
`<out>/manifest.json`. Inputs are the metadata files of every finished run (DONE)
under `runs`, plus the analysis code (the entry's script, load.py, style.py) and the
entry's own config. Runs still in progress are ignored, so rebuilding mid-sweep is safe.
Needs pandas + matplotlib (envs/analysis.yml); no GPU.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

from wmh.config import CONFIG_ROOT, PROJECT_ROOT, load_yaml

ANALYSIS = PROJECT_ROOT / "analysis"
REGISTRY = CONFIG_ROOT / "figures.yaml"
RUN_FILES = ("config.yaml", "meta.json", "status.json", "trace.jsonl", "eval.json")
SHARED_CODE = ("load.py", "style.py")


def _abs(p: str | Path) -> Path:
    p = Path(p)
    return p if p.is_absolute() else PROJECT_ROOT / p


def finished_runs(runs: Path) -> list[Path]:
    return sorted(d.parent for d in runs.rglob("DONE")) if runs.exists() else []


def fingerprint(entry: dict, runs: list[Path]) -> str:
    """Hash of everything the entry's output depends on."""
    h = hashlib.sha256(json.dumps(entry, sort_keys=True).encode())
    for name in (f"{entry['script']}.py", *SHARED_CODE):
        h.update(name.encode() + (ANALYSIS / name).read_bytes())
    root = _abs(entry["runs"])
    for run in runs:
        for name in RUN_FILES:
            f = run / name
            if f.exists():
                st = f.stat()
                h.update(f"{f.relative_to(root)}:{st.st_size}:{st.st_mtime_ns}".encode())
    return h.hexdigest()


def _manifest(out: Path) -> dict:
    p = out / "manifest.json"
    return json.loads(p.read_text()) if p.exists() else {}


def _git_commit() -> str | None:
    try:
        return subprocess.check_output(["git", "-C", str(PROJECT_ROOT), "rev-parse", "--short", "HEAD"],
                                       text=True, stderr=subprocess.DEVNULL).strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return None


def state(entry: dict) -> tuple[str, list[Path], str | None]:
    """("no runs" | "up to date" | "stale", finished runs, fingerprint)."""
    runs = finished_runs(_abs(entry["runs"]))
    if not runs:
        return "no runs", runs, None
    fp = fingerprint(entry, runs)
    m = _manifest(_abs(entry["out"]))
    fresh = m.get("fingerprint") == fp and all((_abs(entry["out"]) / f).exists() for f in m.get("files", []))
    return ("up to date" if fresh else "stale"), runs, fp


def build(entry: dict, force: bool = False) -> str:
    """Rebuild one entry if needed. Returns a one-word outcome for the report."""
    status, runs, fp = state(entry)
    if status == "no runs" or (status == "up to date" and not force):
        return status
    if str(ANALYSIS) not in sys.path:
        sys.path.insert(0, str(ANALYSIS))   # analysis scripts import their siblings by name
    module = importlib.import_module(entry["script"])
    out = _abs(entry["out"])
    try:
        files = module.make(_abs(entry["runs"]), out, **entry.get("options", {}))
    except NotImplementedError:
        return "not implemented"
    out.mkdir(parents=True, exist_ok=True)
    root = _abs(entry["runs"])
    (out / "manifest.json").write_text(json.dumps({
        "fingerprint": fp,
        "built_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git_commit": _git_commit(),
        "script": entry["script"],
        "runs": [str(r.relative_to(root)) for r in runs],
        "files": [str(Path(f).relative_to(out)) for f in files],
    }, indent=2) + "\n")
    return f"built ({len(files)} files)"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", action="append", default=[], metavar="NAME")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--config", type=Path, default=REGISTRY)
    args = ap.parse_args()

    entries = load_yaml(args.config)["figures"]
    if args.only:
        unknown = set(args.only) - {e["name"] for e in entries}
        if unknown:
            raise SystemExit(f"unknown figure entries: {sorted(unknown)}")
        entries = [e for e in entries if e["name"] in args.only]

    failed = False
    for e in entries:
        if args.list:
            status, runs, _ = state(e)
            print(f"{e['name']:12s} {status:11s} {len(runs):3d} runs  {e['runs']} -> {e['out']}")
            continue
        try:
            outcome = build(e, force=args.force)
        except Exception as exc:   # keep going: one broken figure shouldn't block the rest
            failed = True
            outcome = f"FAILED: {type(exc).__name__}: {exc}"
        print(f"{e['name']:12s} {outcome}")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
