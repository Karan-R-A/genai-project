from PIL import Image, ImageDraw

VEHICLE = {"car", "truck", "bus", "motorcycle", "bicycle"}


def draw_boxes(img: Image.Image, boxes: list[dict], width: int = 2, text: bool = True) -> Image.Image:
    out = img.convert("RGB").copy()
    d = ImageDraw.Draw(out)
    w, h = out.size
    for b in boxes:
        x, y, bw, bh = b["box"]
        color = (0, 230, 0) if b["label"] in VEHICLE else (255, 40, 40)
        x0, y0, x1, y1 = x * w, y * h, (x + bw) * w, (y + bh) * h
        d.rectangle([x0, y0, x1, y1], outline=color, width=width)
        if text:
            d.text((x0 + 1, max(0, y0 - 10)), b["label"], fill=color)
    return out
