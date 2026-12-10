import argparse

import cv2
import numpy as np
from PIL import Image

from weather_poc.common import CLEAR, OUT, ROOT, get_logger, load_labels, save_json, set_threads

log = get_logger("check")
SKIP = {"depth", "grids", "report", "reports"}
COCO = {0: "person", 1: "vehicle", 2: "vehicle", 3: "vehicle", 5: "vehicle", 7: "vehicle"}
GT_GROUP = {
    "car": "vehicle",
    "truck": "vehicle",
    "bus": "vehicle",
    "motorcycle": "vehicle",
    "bicycle": "vehicle",
    "pedestrian": "person",
    "rider": "person",
}
MIN_H = 0.04
WEIGHTS = "yolov8s.pt"
_model = None


def model():
    global _model
    if _model is None:
        from ultralytics import YOLO

        ck = ROOT / "checkpoints"
        ck.mkdir(exist_ok=True)
        w = ck / WEIGHTS
        if not w.exists():
            YOLO(WEIGHTS)
            src = ROOT / WEIGHTS
            if src.exists():
                src.replace(w)
        _model = YOLO(str(w if w.exists() else WEIGHTS))
    return _model


def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    i = ix * iy
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i
    return i / u if u > 0 else 0.0


def predict(path):
    r = model().predict(str(path), conf=0.25, device="cpu", verbose=False)[0]
    return [(COCO[int(c)], b) for c, b in zip(r.boxes.cls.tolist(), r.boxes.xyxy.tolist()) if int(c) in COCO]


def evaluate(path, gts):
    w, h = Image.open(path).size
    preds = predict(path)
    hit = {"vehicle": [0, 0], "person": [0, 0]}
    for g in gts:
        x, y, bw, bh = g["box"]
        grp = GT_GROUP.get(g["label"])
        if grp is None or bh < MIN_H:
            continue
        box = (x * w, y * h, (x + bw) * w, (y + bh) * h)
        hit[grp][1] += 1
        if any(pg == grp and iou(box, pb) >= 0.5 for pg, pb in preds):
            hit[grp][0] += 1
    return hit


def edges(path, size):
    g = cv2.cvtColor(np.array(Image.open(path).convert("RGB").resize(size)), cv2.COLOR_RGB2GRAY)
    g = cv2.createCLAHE(3.0, (8, 8)).apply(g)
    m = float(np.median(g))
    return cv2.Canny(g, int(max(0, 0.66 * m)), int(min(255, 1.33 * m))) > 0


def structure(path, gts):
    src = CLEAR / path.name
    size = Image.open(src).size
    mask = np.zeros(size[::-1], bool)
    for g in gts:
        x, y, bw, bh = g["box"]
        if GT_GROUP.get(g["label"]) and bh >= MIN_H:
            mask[int(y * size[1]) : int((y + bh) * size[1]), int(x * size[0]) : int((x + bw) * size[0])] = True
    a = edges(src, size) & mask
    b = cv2.dilate(edges(path, size).astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
    return int((a & b).sum()), int(a.sum())


def rate(a, b):
    return round(a / b, 4) if b else None


def discover():
    d = {"clear": CLEAR}
    if OUT.exists():
        for p in sorted(OUT.iterdir()):
            if p.is_dir() and p.name not in SKIP and not p.name.startswith(("_", ".")) and any(p.glob("*.jpg")):
                d[p.name] = p
    return d


def run(conditions=None):
    set_threads()
    labels = load_labels()
    conds = discover()
    if conditions:
        conds = {k: v for k, v in conds.items() if k in conditions or k == "clear"}
    res = {}
    for name, folder in conds.items():
        tot = {"vehicle": [0, 0], "person": [0, 0]}
        edge = [0, 0]
        per = {}
        for p in sorted(folder.glob("*.jpg")):
            if p.name not in labels:
                continue
            hit = evaluate(p, labels[p.name])
            kept, total_e = structure(p, labels[p.name])
            hit["edges"] = [kept, total_e]
            per[p.name] = hit
            edge[0] += kept
            edge[1] += total_e
            for k in tot:
                tot[k][0] += hit[k][0]
                tot[k][1] += hit[k][1]
        found = tot["vehicle"][0] + tot["person"][0]
        total = tot["vehicle"][1] + tot["person"][1]
        res[name] = {
            "images": len(per),
            "gt_objects": total,
            "recall_vehicle": rate(*tot["vehicle"]),
            "recall_person": rate(*tot["person"]),
            "recall_all": rate(found, total),
            "structure": rate(*edge),
            "per_image": per,
        }
        log.info("done %s", name)
    base = res["clear"]["recall_all"]
    for v in res.values():
        v["retention_vs_clear"] = rate(v["recall_all"], base) if v["recall_all"] is not None and base else None
    save_json(res, OUT / "check.json")
    fmt = "%-12s %6s %6s %8s %8s %8s %9s %9s"
    log.info(fmt, "condition", "imgs", "gt", "veh", "person", "all", "retention", "structure")
    for k, v in res.items():
        log.info(fmt, k, v["images"], v["gt_objects"], v["recall_vehicle"], v["recall_person"], v["recall_all"], v["retention_vs_clear"], v["structure"])
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--conditions", nargs="*")
    run(ap.parse_args().conditions)
