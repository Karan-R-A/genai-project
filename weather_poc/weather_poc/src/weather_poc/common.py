import json
import logging
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
CLEAR = DATA / "clear"
REFERENCE = DATA / "reference"
LABELS = DATA / "labels.json"
OUT = ROOT / "outputs"
LOGS = ROOT / "logs"
VENDOR = ROOT / "vendor"


def get_logger(name: str) -> logging.Logger:
    LOGS.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger
    logger.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(name)s | %(message)s", "%H:%M:%S")
    for h in (logging.StreamHandler(sys.stdout), logging.FileHandler(LOGS / f"{name}.log", encoding="utf-8")):
        h.setFormatter(fmt)
        logger.addHandler(h)
    return logger


def set_threads(n: int | None = None) -> None:
    import torch

    n = n or int(os.environ.get("POC_THREADS", "4"))
    torch.set_num_threads(n)


def clear_images() -> list[Path]:
    return sorted(CLEAR.glob("*.jpg"))


def out_dir(condition: str) -> Path:
    d = OUT / condition
    d.mkdir(parents=True, exist_ok=True)
    return d


def load_labels() -> dict:
    return json.loads(LABELS.read_text())


def save_json(obj, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2))
