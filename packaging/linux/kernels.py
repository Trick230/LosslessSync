"""The bundle's lls-dsp builds really run: the one picked for this CPU and the baseline, which v3 hides.

usage (bundle.py and smoke.sh): lls py packaging/linux/kernels.py
"""
import os

from losslesssync import BIN
from losslesssync.stretch import native, signalsmith

for exe in ("", os.path.join(BIN, "lls-dsp")):
    os.environ["LOSSLESSSYNC_DSP"] = exe
    native.dsp.cache_clear()
    native.has.cache_clear()
    used = native.dsp()
    if not (used and native._cpu_level(used) and native.has("wsola") and signalsmith.available()):
        raise SystemExit(f"lls-dsp does not work: {used}")
    print(f"kernels ok  : {used}")
