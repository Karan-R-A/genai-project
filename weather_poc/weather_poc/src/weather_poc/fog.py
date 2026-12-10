import argparse
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from weather_poc.common import clear_images, get_logger, out_dir, set_threads

log = get_logger("fog")

MODEL = "depth-anything/Depth-Anything-V2-Small-hf"
AIRLIGHT = np.array([0.84, 0.86, 0.88], dtype=np.float32)
PRESETS = {
    "fog_light": {"beta": 1.6, "blur": 2.0, "desat": 0.35},
    "fog_medium": {"beta": 2.8, "blur": 3.0, "desat": 0.5},
    "fog_dense": {"beta": 3.6, "blur": 4.0, "desat": 0.7},
}

_pipe = None


def get_pipe():
    global _pipe
    if _pipe is None:
        from transformers import pipeline

        set_threads()
        _pipe = pipeline("depth-estimation", model=MODEL, device=-1)
    return _pipe


def estimate_distance(img: Image.Image) -> tuple[np.ndarray, np.ndarray]:
    raw = np.array(get_pipe()(img)["predicted_depth"].squeeze(), dtype=np.float32)
    raw = cv2.resize(raw, img.size, interpolation=cv2.INTER_CUBIC)
    lo = np.percentile(raw, 2)
    hi = np.percentile(raw[: int(raw.shape[0] * 0.6)], 99)
    inv = np.clip((raw - lo) / (hi - lo + 1e-6), 0, 1)
    d = (1 - inv) ** 1.7
    h = d.shape[0]
    sky = inv < 0.08
    sky[int(h * 0.55):] = False
    sky = cv2.GaussianBlur(sky.astype(np.float32), (0, 0), 6)
    d = np.maximum(d, sky)
    d = cv2.GaussianBlur(d, (0, 0), 1.5)
    return np.clip(d, 0, 1), inv


def apply_fog(rgb: np.ndarray, d: np.ndarray, beta: float, blur: float, desat: float) -> np.ndarray:
    j = rgb.astype(np.float32) / 255
    t = np.exp(-beta * d)[..., None]
    far = (1 - t)
    sharp = j
    soft = cv2.GaussianBlur(j, (0, 0), blur)
    j = sharp * (1 - far * 0.8) + soft * (far * 0.8)
    gray = j.mean(axis=2, keepdims=True)
    s = 1 - desat * far
    j = gray + (j - gray) * s
    m = j.mean()
    j = m + (j - m) * (1 - 0.3 * far)
    out = j * t + AIRLIGHT * (1 - t)
    return (np.clip(out, 0, 1) * 255).astype(np.uint8)


def resolve(images) -> list[Path]:
    if images is None:
        return clear_images()
    p = Path(images)
    if p.is_dir():
        return sorted(p.glob("*.jpg"))
    return sorted(p.parent.glob(p.name))


def run(levels=("fog_light", "fog_medium", "fog_dense"), images=None) -> None:
    paths = resolve(images)
    depth_dir = out_dir("depth")
    dirs = {lv: out_dir(lv) for lv in levels}
    for path in paths:
        todo = [lv for lv in levels if not (dirs[lv] / path.name).exists()]
        depth_path = depth_dir / path.name
        if not todo and depth_path.exists():
            continue
        t0 = time.time()
        img = Image.open(path).convert("RGB")
        d, _ = estimate_distance(img)
        if not depth_path.exists():
            col = cv2.applyColorMap((255 - d * 255).astype(np.uint8), cv2.COLORMAP_TURBO)
            cv2.imwrite(str(depth_path), col, [cv2.IMWRITE_JPEG_QUALITY, 95])
        rgb = np.array(img)
        for lv in todo:
            out = apply_fog(rgb, d, **PRESETS[lv])
            cv2.imwrite(str(dirs[lv] / path.name), cv2.cvtColor(out, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 95])
        log.info("%s %s %.2fs", path.name, todo, time.time() - t0)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--images")
    ap.add_argument("--levels", nargs="+", default=list(PRESETS))
    a = ap.parse_args()
    run(tuple(a.levels), a.images)
