import argparse
import os
import time

parser = argparse.ArgumentParser()
parser.add_argument("--n", type=int, default=20)
parser.add_argument("--threads", type=int, default=12)
parser.add_argument("--skip", nargs="*", default=[], choices=["vendor", "data", "genai", "fog", "fallback", "check", "metrics", "report"])
args = parser.parse_args()
os.environ["POC_THREADS"] = str(args.threads)

import setup_vendor
from weather_poc import check, data, fallback, fog, genai, metrics, report
from weather_poc.common import get_logger, set_threads

log = get_logger("run_poc")
set_threads()

steps = [
    ("vendor", setup_vendor.main),
    ("data", lambda: data.prepare(n=args.n)),
    ("genai", genai.run),
    ("fog", fog.run),
    ("fallback", fallback.run),
    ("check", check.run),
    ("metrics", metrics.run),
    ("report", report.run),
]

total = time.perf_counter()
for name, fn in steps:
    if name in args.skip:
        log.info("skip %s", name)
        continue
    t = time.perf_counter()
    log.info("start %s", name)
    fn()
    log.info("done %s in %.1fs", name, time.perf_counter() - t)
log.info("all done in %.1fs", time.perf_counter() - total)
