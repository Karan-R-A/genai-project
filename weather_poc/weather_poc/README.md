# Weather Augmentation POC

Turns real clear-daytime driving images into **night, rain, night+rain and fog** versions with generative AI, keeping the original bounding-box labels valid. CPU only.

## See results (no install)

Open `outputs/report.html`. Raw numbers: `outputs/metrics/*.csv`, `outputs/metrics/summary.json`.

## Reproduce

Needs Python 3.12 via [uv](https://docs.astral.sh/uv/), ~16 GB RAM, ~10 GB disk, internet. CPU only.

```bash
uv sync
uv run python scripts/run_poc.py --n 20
```

Shipped outputs are skipped (already exist). To regenerate from scratch, delete `outputs/` first.

| | Time (i5-12500H, 12 threads) |
|---|---|
| model downloads (once, ~8.5 GB: sd-turbo, 2 CycleGAN-Turbo checkpoints, Depth Anything V2 Small, YOLOv8s) | ~10 min on fast internet |
| GenAI night/rain/night+rain, 20 images | ~27 min |
| fog + fallback + check + report | ~2 min |

Quick check without GenAI: `uv run python scripts/run_poc.py --skip genai`.

## Pipeline

| Step | Module | What |
|---|---|---|
| vendor | `scripts/setup_vendor.py` | clone img2img-turbo, patch for CPU, fetch checkpoints (HF mirror) |
| data | `weather_poc/data.py` | pick N clear-daytime BDD100K images with cars + pedestrians, GT boxes, real night/rain references |
| genai | `weather_poc/genai.py` | CycleGAN-Turbo `day_to_night`, `clear_to_rainy`, chained night+rain |
| fog | `weather_poc/fog.py` | Depth Anything V2 depth + atmospheric scattering (light / medium / dense) |
| fallback | `weather_poc/fallback.py` | procedural night / rain baseline for comparison |
| check | `weather_poc/check.py` | YOLOv8s recall on original GT boxes + edge structure score |
| report | `weather_poc/report.py` | grids with GT boxes + metrics → `outputs/report.html` |

Outputs keep the source filename in `outputs/<condition>/`, so `data/labels.json` applies to every generated image.

## Data

`dgural/bdd100k` on Hugging Face: 10k BDD100K images with boxes and weather/time-of-day tags, no login. BDD100K licence: research use.

## Options

`--n` images, `--threads` CPU threads, `--skip vendor data genai fog fallback check report`.
Logs in `logs/`.