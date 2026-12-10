import argparse
import gc
import sys
import time
from pathlib import Path

import torch
from PIL import Image
from torchvision import transforms

from weather_poc.common import ROOT, VENDOR, clear_images, get_logger, out_dir, set_threads

log = get_logger("genai")

SRC = VENDOR / "img2img-turbo" / "src"
CKPT = ROOT / "checkpoints"
SIZE = 512
NORM = transforms.Normalize([0.5], [0.5])


class Translator:
    def __init__(self, name: str):
        if name not in ("day_to_night", "clear_to_rainy"):
            raise ValueError(name)
        if str(SRC) not in sys.path:
            sys.path.insert(0, str(SRC))
        from cyclegan_turbo import CycleGAN_Turbo

        t0 = time.time()
        self.name = name
        m = CycleGAN_Turbo(pretrained_name=name, ckpt_folder=str(CKPT)).eval()
        with torch.inference_mode():
            ids = m.tokenizer(m.caption, max_length=m.tokenizer.model_max_length, padding="max_length", truncation=True, return_tensors="pt").input_ids
            self.emb = m.text_encoder(ids)[0].clone()
        del m.text_encoder
        if m.direction == "a2b":
            m.vae_enc.vae_b2a = m.vae_dec.vae_b2a = m.vae_b2a = None
        gc.collect()
        self.model = m
        log.info("loaded %s in %.1fs", name, time.time() - t0)

    @torch.inference_mode()
    def __call__(self, img: Image.Image) -> Image.Image:
        size = img.size
        x = transforms.ToTensor()(img.convert("RGB").resize((SIZE, SIZE), Image.LANCZOS))
        y = self.model(NORM(x).unsqueeze(0), caption_emb=self.emb)[0]
        y = (y.clamp(-1, 1) * 0.5 + 0.5).cpu()
        return transforms.ToPILImage()(y).resize(size, Image.LANCZOS)


def resolve(images) -> list[Path]:
    if images is None:
        return clear_images()
    out = []
    for item in [images] if isinstance(images, (str, Path)) else images:
        p = Path(item)
        if p.is_dir():
            out += sorted(p.glob("*.jpg"))
        elif p.is_file():
            out.append(p)
        else:
            out += sorted(p.parent.glob(p.name))
    return out


JOBS = (("clear_to_rainy", "rain", None), ("day_to_night", "night", None), ("day_to_night", "night_rain", "rain"))


def run(conditions=("night", "rain", "night_rain"), images=None) -> None:
    set_threads()
    paths = resolve(images)
    needed = set(conditions) | ({"rain"} if "night_rain" in conditions else set())
    t_all = time.time()
    for name in dict.fromkeys(m for m, c, _ in JOBS if c in needed):
        todo = [(c, src, p) for m, c, src in JOBS if m == name and c in needed for p in paths if not (out_dir(c) / p.name).exists()]
        if not todo:
            log.info("%s: nothing to do", name)
            continue
        model = Translator(name)
        for c, src, p in todo:
            t0 = time.time()
            img = Image.open(out_dir(src) / p.name if src else p).convert("RGB")
            model(img).save(out_dir(c) / p.name, quality=95)
            log.info("%s %s %.1fs", c, p.name, time.time() - t0)
        del model
        gc.collect()
    log.info("done in %.1fs", time.time() - t_all)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--images")
    ap.add_argument("--conditions", nargs="+", default=["night", "rain", "night_rain"], choices=["night", "rain", "night_rain"])
    a = ap.parse_args()
    run(tuple(a.conditions), a.images)


if __name__ == "__main__":
    main()
