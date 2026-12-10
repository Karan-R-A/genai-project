import csv
import json
import os
import platform
import re
from collections import defaultdict
from datetime import datetime

from weather_poc.common import LOGS, OUT, clear_images, get_logger, save_json

log = get_logger("metrics")
DIR = OUT / "metrics"

METHOD = {
    "clear": "original",
    "night": "genai_cyclegan_turbo",
    "rain": "genai_cyclegan_turbo",
    "night_rain": "genai_cyclegan_turbo_x2",
    "fog_light": "depth_physics",
    "fog_medium": "depth_physics",
    "fog_dense": "depth_physics",
    "fb_night": "procedural",
    "fb_rain": "procedural",
}
MODELS = {
    "genai": "CycleGAN-Turbo (img2img-turbo) day_to_night, clear_to_rainy on stabilityai/sd-turbo",
    "depth": "depth-anything/Depth-Anything-V2-Small-hf",
    "detector": "ultralytics yolov8s.pt (COCO)",
}
PATTERNS = {
    "genai": re.compile(r"^(\S+) INFO genai \| (night_rain|night|rain) (\S+\.jpg) ([\d.]+)s$"),
    "fallback": re.compile(r"^(\S+) INFO fallback \| (fb_\w+) (\S+\.jpg) ([\d.]+)s$"),
    "fog": re.compile(r"^(\S+) INFO fog \| (\S+\.jpg) \[(.*)\] ([\d.]+)s$"),
}


def _write(name, rows):
    if not rows:
        return
    path = DIR / name
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    log.info("%s rows=%d", path.name, len(rows))


def timings():
    names = {p.name for p in clear_images()}
    latest = {}
    for stage, pat in PATTERNS.items():
        path = LOGS / f"{stage}.log"
        if not path.exists():
            continue
        for line in path.read_text(encoding="utf-8").splitlines():
            m = pat.match(line)
            if not m:
                continue
            if stage == "fog":
                t, img, conds, s = m.groups()
                for c in re.findall(r"'(\w+)'", conds):
                    latest[(c, img)] = (stage, t, float(s) / max(1, conds.count("'") // 2))
            else:
                t, c, img, s = m.groups()
                latest[(c, img)] = (stage, t, float(s))
    return [
        {"stage": st, "condition": c, "image": img, "seconds": round(s, 3), "logged_at": t}
        for (c, img), (st, t, s) in sorted(latest.items())
        if img in names
    ]


def run():
    DIR.mkdir(parents=True, exist_ok=True)
    check = json.loads((OUT / "check.json").read_text())
    cond_rows, img_rows = [], []
    for c, m in check.items():
        cond_rows.append(
            {
                "condition": c,
                "method": METHOD.get(c, ""),
                "images": m["images"],
                "gt_objects": m["gt_objects"],
                "recall_vehicle": m["recall_vehicle"],
                "recall_person": m["recall_person"],
                "recall_all": m["recall_all"],
                "retention_vs_clear": m["retention_vs_clear"],
                "edge_structure": m.get("structure"),
            }
        )
        for img, h in m["per_image"].items():
            found = h["vehicle"][0] + h["person"][0]
            total = h["vehicle"][1] + h["person"][1]
            e = h.get("edges", [0, 0])
            img_rows.append(
                {
                    "condition": c,
                    "method": METHOD.get(c, ""),
                    "image": img,
                    "vehicle_found": h["vehicle"][0],
                    "vehicle_total": h["vehicle"][1],
                    "person_found": h["person"][0],
                    "person_total": h["person"][1],
                    "recall_all": round(found / total, 4) if total else None,
                    "edges_kept": e[0],
                    "edges_total": e[1],
                    "edge_structure": round(e[0] / e[1], 4) if e[1] else None,
                }
            )
    t_rows = timings()
    _write("condition_metrics.csv", cond_rows)
    _write("per_image_metrics.csv", img_rows)
    _write("timings.csv", t_rows)
    speed = defaultdict(list)
    for r in t_rows:
        speed[r["condition"]].append(r["seconds"])
    save_json(
        {
            "generated_at": datetime.now().isoformat(timespec="seconds"),
            "dataset": "BDD100K via HF dgural/bdd100k, clear+daytime, >=1 car and >=1 pedestrian",
            "images": len(clear_images()),
            "hardware": {"cpu": platform.processor(), "threads": int(os.environ.get("POC_THREADS", "4")), "gpu": None},
            "models": MODELS,
            "eval": {"detector_conf": 0.25, "iou": 0.5, "min_gt_height": 0.04, "edge_tolerance_px": 3},
            "conditions": {r["condition"]: r for r in cond_rows},
            "seconds_per_image": {c: round(sum(v) / len(v), 2) for c, v in sorted(speed.items())},
        },
        DIR / "summary.json",
    )
    log.info("metrics -> %s", DIR)


if __name__ == "__main__":
    run()
