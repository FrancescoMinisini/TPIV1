"""Run folders: each run of 2b.py writes all its files into out/<run name>/."""
from datetime import datetime
from pathlib import Path

OUT_DIR = Path(__file__).resolve().parent / "out"   # next to this file, whatever the working directory


def new_run(name=None):
    """Create out/<name>/; the default name is the start time, e.g. 2026-12-14_153000."""
    path = OUT_DIR / (name or datetime.now().strftime("%Y-%m-%d_%H%M%S"))
    path.mkdir(parents=True)    # FileExistsError instead of overwriting an earlier run
    return path


def find_run(name=None):
    """An existing run: a folder name in out/, or a path. Default: the newest run in out/."""
    if name is None:
        runs = [p for p in OUT_DIR.glob("*") if p.is_dir()]
        if not runs:
            raise FileNotFoundError(f"no runs in {OUT_DIR}")
        return max(runs, key=lambda p: p.stat().st_mtime)
    for path in (OUT_DIR / name, Path(name)):
        if path.is_dir():
            return path
    raise FileNotFoundError(f"no run {name!r}: not a folder in {OUT_DIR}, nor a path")
