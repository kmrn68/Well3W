"""Download the 3W classes used here (0 normal, 3 severe slugging, 4 flow instability)
from the Petrobras 3W repository into ./data (about 400 MB). Needs git.

Run:  python download_data.py
"""
import shutil
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
URL = "https://github.com/petrobras/3W"
KEEP = ["0", "3", "4"]


def run(*cmd, cwd=None):
    subprocess.run(cmd, cwd=cwd, check=True)


if (ROOT / "data" / "3").exists():
    raise SystemExit("data/ already exists - nothing to do.")
with tempfile.TemporaryDirectory() as tmp:
    repo = Path(tmp) / "3w"
    run("git", "clone", "--depth", "1", "--filter=blob:none", "--no-checkout", URL, str(repo))
    run("git", "sparse-checkout", "set", "--no-cone",
        *[f"/dataset/{k}/" for k in KEEP], "/dataset/dataset.ini", cwd=repo)
    run("git", "checkout", cwd=repo)
    (ROOT / "data").mkdir()
    for k in KEEP + ["dataset.ini"]:
        src = repo / "dataset" / k
        dst = ROOT / "data" / k
        shutil.copytree(src, dst) if src.is_dir() else shutil.copy(src, dst)
print("Done:", ROOT / "data")
