import argparse
import time
import zlib
from pathlib import Path

import cv2
import numpy as np

from weather_poc.common import clear_images, get_logger, out_dir

log = get_logger("fallback")


def rng_for(path: Path) -> np.random.Generator:
    return np.random.default_rng(zlib.crc32(path.name.encode()))


def night(bgr: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    f = bgr.astype(np.float32) / 255
    lum = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255
    dark = np.power(f, 2.4) * 0.55
    hsv = cv2.cvtColor((np.clip(dark, 0, 1) * 255).astype(np.uint8), cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[..., 1] *= 0.6
    dark = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR).astype(np.float32) / 255
    dark *= np.array([1.25, 1.0, 0.8], dtype=np.float32)
    h = lum.shape[0]
    sky = np.zeros_like(lum)
    sky[: int(h * 0.35)] = 1
    sky = cv2.GaussianBlur(sky, (0, 0), 25)[..., None]
    dark = dark * (1 - 0.5 * sky)
    mask = (lum > 0.82).astype(np.uint8)
    mask[: int(h * 0.3)] = 0
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask)
    small = np.zeros_like(lum)
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] < 1500:
            small[lab == i] = 1
    glow = cv2.GaussianBlur(small, (0, 0), 14) * 1.6 + cv2.GaussianBlur(small, (0, 0), 4) * 0.8
    warm = np.array([0.35, 0.7, 1.0], dtype=np.float32)
    dark = dark + glow[..., None] * warm
    dark += rng.normal(0, 0.025, dark.shape).astype(np.float32)
    return (np.clip(dark, 0, 1) * 255).astype(np.uint8)


def streaks(shape: tuple, rng: np.random.Generator, angle: float = 12, length: int = 31) -> np.ndarray:
    h, w = shape[:2]
    noise = (rng.random((h, w)) > 0.9965).astype(np.float32) * rng.random((h, w)).astype(np.float32)
    k = np.zeros((length, length), np.float32)
    k[:, length // 2] = 1
    m = cv2.getRotationMatrix2D((length / 2 - 0.5, length / 2 - 0.5), angle, 1)
    k = cv2.warpAffine(k, m, (length, length))
    k /= k.sum()
    s = cv2.filter2D(noise, -1, k * length * 0.6)
    s2 = cv2.filter2D(
        (rng.random((h, w)) > 0.9985).astype(np.float32), -1, cv2.warpAffine(np.pad(k[:, :], 0), m, (length, length)) * length
    )
    return np.clip(s + s2, 0, 1)


def rain(bgr: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    f = bgr.astype(np.float32) / 255
    f = np.power(f, 1.25) * 0.72
    m = f.mean()
    f = m + (f - m) * 0.8
    f = cv2.GaussianBlur(f, (0, 0), 1.2)
    f = f * np.array([1.05, 1.0, 0.95], dtype=np.float32)
    s = streaks(f.shape, rng)
    s = cv2.GaussianBlur(s, (0, 0), 0.6)
    f = f * (1 - 0.3 * s[..., None]) + 0.3 * s[..., None] * 0.9
    haze = np.array([0.55, 0.55, 0.55], dtype=np.float32)
    f = f * 0.9 + haze * 0.1
    return (np.clip(f, 0, 1) * 255).astype(np.uint8)


FUNCS = {"fb_night": night, "fb_rain": rain}


def resolve(images) -> list[Path]:
    if images is None:
        return clear_images()
    p = Path(images)
    if p.is_dir():
        return sorted(p.glob("*.jpg"))
    return sorted(p.parent.glob(p.name))


def run(conditions=("fb_night", "fb_rain"), images=None) -> None:
    paths = resolve(images)
    for c in conditions:
        d = out_dir(c)
        for path in paths:
            dst = d / path.name
            if dst.exists():
                continue
            t0 = time.time()
            out = FUNCS[c](cv2.imread(str(path)), rng_for(path))
            cv2.imwrite(str(dst), out, [cv2.IMWRITE_JPEG_QUALITY, 95])
            log.info("%s %s %.2fs", c, path.name, time.time() - t0)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--images")
    ap.add_argument("--conditions", nargs="+", default=list(FUNCS))
    a = ap.parse_args()
    run(tuple(a.conditions), a.images)
