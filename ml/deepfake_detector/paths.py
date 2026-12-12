"""Where everything lives on disk. All of it is derived from the repo root."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
RAW = DATA / "raw"              # untouched downloads
FACES = DATA / "faces"          # aligned face crops, packed into shards
RUNS = ROOT / "runs"            # checkpoints, logs and metrics of training runs
ASSETS = ROOT / "ml" / "assets" # small files that are committed (face detector)
REPORTS = ROOT / "reports"      # committed metrics and figures
WEB_MODELS = ROOT / "web" / "public" / "models"
