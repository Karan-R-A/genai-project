import re
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from weather_poc.common import ROOT, VENDOR, get_logger

log = get_logger("setup_vendor")

CKPT = ROOT / "checkpoints"
MIRROR = "qninhdt/img2img-turbo"
CKPTS = ("day2night.pkl", "clear2rainy.pkl")

REPO = "https://github.com/GaParmar/img2img-turbo"
DEST = VENDOR / "img2img-turbo"
FILES = ("src/cyclegan_turbo.py", "src/model.py")

RULES = (
    (re.compile(r"^[ \t]*self\.\w+\.cuda\(\)[ \t]*\n", re.M), "", "drop bare .cuda() statements"),
    (re.compile(r"\.cuda\(\)"), "", "remove .cuda()"),
    (re.compile(r"device=\"cuda\""), 'device="cpu"', 'device="cuda" -> "cpu"'),
    (
        re.compile(r"torch\.load\(((?:(?!map_location)[^()])*)\)"),
        r'torch.load(\1, map_location="cpu", weights_only=False)',
        "torch.load -> cpu map_location",
    ),
)


def clone() -> None:
    if (DEST / ".git").exists():
        log.info("vendor present: %s", DEST)
        return
    VENDOR.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "clone", "--depth", "1", REPO, str(DEST)], check=True)
    log.info("cloned %s", REPO)


def patch(rel: str) -> None:
    path = DEST / rel
    text = path.read_text(encoding="utf-8")
    for pattern, repl, label in RULES:
        text, n = pattern.subn(repl, text)
        if n:
            log.info("%s: %s x%d", rel, label, n)
    if text != path.read_text(encoding="utf-8"):
        path.write_text(text, encoding="utf-8")
    else:
        log.info("%s: already patched", rel)


def fetch_ckpts() -> None:
    from huggingface_hub import HfApi, hf_hub_download

    CKPT.mkdir(parents=True, exist_ok=True)
    files = {f.path: f.size for f in HfApi().list_repo_tree(MIRROR) if getattr(f, "size", None)}
    for name in CKPTS:
        dest = CKPT / name
        parts = sorted(p for p in files if p.startswith(name + "."))
        size = sum(files[p] for p in parts)
        if dest.exists() and dest.stat().st_size == size:
            log.info("%s present (%d bytes)", name, size)
            continue
        tmp = dest.with_suffix(".part")
        with open(tmp, "wb") as out:
            for p in parts:
                log.info("fetch %s/%s", MIRROR, p)
                with open(hf_hub_download(MIRROR, p), "rb") as f:
                    shutil.copyfileobj(f, out, 16 << 20)
        if tmp.stat().st_size != size:
            raise RuntimeError(f"{name}: size {tmp.stat().st_size} != {size}")
        tmp.replace(dest)
        log.info("%s ok (%d bytes)", name, size)


def main() -> None:
    clone()
    for rel in FILES:
        patch(rel)
    fetch_ckpts()


if __name__ == "__main__":
    main()
