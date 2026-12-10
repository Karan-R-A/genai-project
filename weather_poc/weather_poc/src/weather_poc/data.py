import argparse
import json
import random
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

from weather_poc.common import CLEAR, DATA, LABELS, REFERENCE, get_logger, save_json

log = get_logger("data")
URL = "https://huggingface.co/datasets/dgural/bdd100k/resolve/main/"
KEEP = {"car", "truck", "bus", "pedestrian", "rider", "bicycle", "motorcycle"}


def lab(s, k):
    v = s.get(k)
    return v.get("label") if isinstance(v, dict) else None


def dets(s):
    return ((s.get("detections") or {}).get("detections")) or []


def fetch(item):
    s, dest = item
    if dest.exists() and dest.stat().st_size > 0:
        return True
    dest.parent.mkdir(parents=True, exist_ok=True)
    for i in range(4):
        try:
            r = requests.get(URL + s["filepath"], timeout=60)
            r.raise_for_status()
            dest.write_bytes(r.content)
            return True
        except requests.RequestException as e:
            log.warning("retry %d %s: %s", i, s["filepath"], e)
            time.sleep(1 + i)
    return False


def download(items):
    with ThreadPoolExecutor(8) as ex:
        return sum(ex.map(fetch, items))


def diverse(pool, n, rng):
    groups = defaultdict(list)
    for s in pool:
        groups[lab(s, "scene") or "other"].append(s)
    for g in groups.values():
        rng.shuffle(g)
    order = sorted(groups)
    picked = []
    while len(picked) < n and any(groups.values()):
        for k in order:
            if groups[k] and len(picked) < n:
                picked.append(groups[k].pop())
    return picked


def good(s):
    d = dets(s)
    cars = any(x["label"] == "car" and x["bounding_box"][3] >= 0.05 for x in d)
    peds = any(x["label"] == "pedestrian" and x["bounding_box"][3] >= 0.08 for x in d)
    return cars and peds


def index():
    path = DATA / "samples.json"
    if not path.exists():
        log.info("fetch %s", URL + "samples.json")
        fetch(({"filepath": "samples.json"}, path))
    return json.loads(path.read_text())["samples"]


def prepare(n=20, n_ref=4, seed=0):
    samples = index()
    rng = random.Random(seed)
    pool = [s for s in samples if lab(s, "weather") == "clear" and lab(s, "timeofday") == "daytime" and good(s)]
    chosen = diverse(pool, n, rng)
    labels, items = {}, []
    for s in chosen:
        name = Path(s["filepath"]).name
        labels[name] = [{"label": d["label"], "box": d["bounding_box"]} for d in dets(s) if d["label"] in KEEP]
        items.append((s, CLEAR / name))
    log.info("pool %d chosen %d scenes %s", len(pool), len(chosen), dict(Counter(lab(s, "scene") for s in chosen)))
    ok = download(items)
    save_json({k: v for k, v in labels.items() if (CLEAR / k).exists()}, LABELS)
    log.info("clear downloaded %d/%d", ok, len(items))
    used = {s["filepath"] for s in chosen}
    refs = {
        "night": [s for s in samples if lab(s, "timeofday") == "night" and s["filepath"] not in used],
        "rainy": [s for s in samples if lab(s, "weather") == "rainy" and lab(s, "timeofday") == "daytime" and s["filepath"] not in used],
    }
    for k, pool_k in refs.items():
        pick = diverse(pool_k, n_ref, rng)
        got = download([(s, REFERENCE / k / Path(s["filepath"]).name) for s in pick])
        log.info("reference %s %d/%d", k, got, len(pick))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--n-ref", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    prepare(a.n, a.n_ref, a.seed)
