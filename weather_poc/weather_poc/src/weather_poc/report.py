import base64
import io
import json

from PIL import Image, ImageDraw

from weather_poc.common import CLEAR, OUT, REFERENCE, clear_images, get_logger, load_labels
from weather_poc.viz import draw_boxes

log = get_logger("report")

LAYOUT = [["clear", "night", "rain", "night_rain"], ["clear", "fog_light", "fog_medium", "fog_dense"]]
BASELINE = [["clear", "fb_night", "fb_rain"]]
THUMB = (640, 360)
HEAD = 24


def _src(cond: str, name: str):
    p = CLEAR / name if cond == "clear" else OUT / cond / name
    return p if p.exists() else None


def _tile(cond: str, name: str, boxes: list) -> Image.Image:
    p = _src(cond, name)
    if p is None:
        return Image.new("RGB", THUMB, (40, 40, 40))
    return draw_boxes(Image.open(p).convert("RGB").resize(THUMB, Image.LANCZOS), boxes, text=False)


def _row(layout: list[list[str]], name: str, boxes: list) -> Image.Image:
    cols = max(len(r) for r in layout)
    canvas = Image.new("RGB", (THUMB[0] * cols, (THUMB[1] + HEAD) * len(layout)), "white")
    d = ImageDraw.Draw(canvas)
    for j, conds in enumerate(layout):
        y = j * (THUMB[1] + HEAD)
        for i, c in enumerate(conds):
            canvas.paste(_tile(c, name, boxes), (i * THUMB[0], y + HEAD))
            d.text((i * THUMB[0] + 8, y + 6), c, fill="black")
    return canvas


def _b64(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=85)
    return base64.b64encode(buf.getvalue()).decode()


METHOD = {
    "clear": "original",
    "night": "GenAI: CycleGAN-Turbo",
    "rain": "GenAI: CycleGAN-Turbo",
    "night_rain": "GenAI: CycleGAN-Turbo x2",
    "fog_light": "Depth AI + physics",
    "fog_medium": "Depth AI + physics",
    "fog_dense": "Depth AI + physics",
    "fb_night": "procedural baseline",
    "fb_rain": "procedural baseline",
}
KEYS = [
    ("images", "images"),
    ("gt_objects", "GT objects"),
    ("recall_vehicle", "vehicle recall"),
    ("recall_person", "person recall"),
    ("recall_all", "overall recall"),
    ("retention_vs_clear", "recall vs clear"),
    ("structure", "edges kept in GT boxes"),
]


def _table(check: dict) -> str:
    head = "".join(f"<th>{h}</th>" for h in ["condition", "method", *(h for _, h in KEYS)])
    rows = []
    for cond in [c for c in METHOD if c in check] + [c for c in check if c not in METHOD]:
        m = check[cond]
        cells = "".join(f"<td>{m[k]:.2f}</td>" if isinstance(m.get(k), float) else f"<td>{m.get(k, '')}</td>" for k, _ in KEYS)
        rows.append(f"<tr><td>{cond}</td><td>{METHOD.get(cond, '')}</td>{cells}</tr>")
    return f"<table><tr>{head}</tr>{''.join(rows)}</table>"


def run(n_rows: int = 6) -> None:
    labels = load_labels()
    names = [p.name for p in clear_images()]
    grids = OUT / "grids"
    grids.mkdir(parents=True, exist_ok=True)
    sections = []
    for name in names:
        row = _row(LAYOUT, name, labels.get(name, []))
        row.save(grids / name, quality=90)
        if len(sections) < n_rows:
            sections.append(f'<img src="data:image/jpeg;base64,{_b64(row)}">')
    log.info("grids=%d -> %s", len(names), grids)

    base = [f'<img src="data:image/jpeg;base64,{_b64(_row(BASELINE, n, labels.get(n, [])))}">' for n in names[:2]]
    refs = []
    for kind in ("night", "rainy"):
        imgs = sorted((REFERENCE / kind).glob("*.jpg"))[:4]
        if imgs:
            strip = Image.new("RGB", (THUMB[0] * len(imgs), THUMB[1]))
            for i, p in enumerate(imgs):
                strip.paste(Image.open(p).convert("RGB").resize(THUMB, Image.LANCZOS), (i * THUMB[0], 0))
            refs.append(f'<h3>real {kind}</h3><img src="data:image/jpeg;base64,{_b64(strip)}">')

    check_path = OUT / "check.json"
    check = json.loads(check_path.read_text()) if check_path.exists() else {}
    html = f"""<!doctype html><html><head><meta charset="utf-8"><title>Weather Augmentation POC</title>
<style>body{{font-family:system-ui,sans-serif;margin:24px;background:#fafafa;color:#111}}img{{max-width:100%;display:block;margin:8px 0 24px}}
table{{border-collapse:collapse;margin:12px 0}}td,th{{border:1px solid #ccc;padding:6px 10px;text-align:right}}td:first-child,th:first-child{{text-align:left}}</style></head><body>
<h1>Clear → Night / Rain / Fog: GenAI augmentation POC</h1>
<p>Input: real BDD100K clear-daytime images. Night and rain: CycleGAN-Turbo (one-step diffusion, pretrained). Fog: Depth Anything V2 + atmospheric scattering model. Boxes drawn are the <b>original ground-truth labels</b>, unchanged.</p>
<h2>Metrics</h2>{_table(check)}
<p><b>Recall</b>: share of original GT objects that an off-the-shelf, clear-weather-trained YOLOv8s still finds (IoU≥0.5). A drop means the condition is genuinely hard for today's detector, which is exactly the data gap we want to fill.<br>
<b>Edges kept in GT boxes</b>: share of object outlines inside the original boxes still present in the generated image (±3 px). High = objects did not move, so the original labels stay valid. Fog lowers it by hiding far objects, not by moving them: fog is applied per pixel, so geometry is exact by construction.</p>
<h2>Generated conditions</h2>{''.join(sections)}
<h2>Procedural baseline (for comparison)</h2>{''.join(base)}
<h2>Real adverse-weather reference (BDD100K)</h2>{''.join(refs)}
</body></html>"""
    (OUT / "report.html").write_text(html, encoding="utf-8")
    log.info("report -> %s", OUT / "report.html")


if __name__ == "__main__":
    run()
