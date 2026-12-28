"""Synthetic end-to-end check: build each case, sync it, compare with the ground truth.

usage: python tools/run_synth.py [OUT_ROOT] [--cases pal,tempo,none,drop_pal,...]

Cases: pal, tempo, none (the TV speed-up), drop_<variant> (with TV signal dropouts), ad,
recap, intro, credits, credits_tempo (an ad break, a recap at the start, a different intro,
sped-up credits, also on a time-stretched source), mono and surround
(TV layouts), wrong (another episode sharing the opening titles: must be refused),
pal_near (a speed-up a little off PAL, synced with --speed pal) and forced_wrong (no
speed-up, synced with --speed pal: must fall back to detection), tempo_forced (a
time-stretched source with an ad break, synced with --speed pal: must keep it).
Each runs make_synth.py, `losslesssync sync` and check.py; exit code 0 when every case
passes.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
CASES = {
    "pal": ["--variant", "pal"], "tempo": ["--variant", "tempo"], "none": ["--variant", "none"],
    "drop_pal": ["--variant", "pal", "--dropouts"],
    "drop_tempo": ["--variant", "tempo", "--dropouts"],
    "drop_none": ["--variant", "none", "--dropouts"],
    "ad": ["--variant", "pal", "--ad"], "recap": ["--variant", "pal", "--recap"],
    "intro": ["--variant", "pal", "--intro"],
    "credits": ["--variant", "pal", "--credits"],
    "credits_tempo": ["--variant", "tempo", "--credits"],
    "mono": ["--variant", "pal", "--channels", "1"],
    "surround": ["--variant", "none", "--channels", "6"],
    "wrong": ["--variant", "pal", "--wrong"],
    "pal_near": ["--variant", "pal", "--speed", "1.042"],
    "forced_wrong": ["--variant", "none"],
    "tempo_forced": ["--variant", "tempo", "--ad"],
}
# cases synced with a forced speed (the window's speed lists): a hint, not the exact ratio
FORCED = {"pal_near": "pal", "forced_wrong": "pal", "tempo_forced": "pal"}
# cases the sync must refuse, with this in its log
REFUSE = {"wrong": "wrong file"}


def run_case(out_root: str, case: str) -> bool:
    d = os.path.join(out_root, case)
    env = dict(os.environ, PYTHONPATH=os.path.join(ROOT, "src") + os.pathsep + os.environ.get("PYTHONPATH", ""))
    py = sys.executable
    subprocess.run([py, os.path.join(HERE, "make_synth.py"), d, *CASES[case]], check=True, env=env)
    log = os.path.join(d, "sync.log")
    with open(log, "w", encoding="utf-8") as f:
        r = subprocess.run([py, "-m", "losslesssync", "sync", "--ref", os.path.join(d, "ref.mka"),
                            "--src", os.path.join(d, "tv.ts"), "-o", os.path.join(d, "out.flac"),
                            "--report", os.path.join(d, "report.json"),
                            *(["--speed", FORCED[case]] if case in FORCED else [])],
                           stdout=f, stderr=subprocess.STDOUT, env=env, check=False)
    if case in REFUSE:
        with open(log, encoding="utf-8") as f:
            ok = r.returncode != 0 and REFUSE[case] in f.read()
        print(f"{case}: {'PASS (refused)' if ok else 'FAIL (not refused), see ' + log}")
        return ok
    if r.returncode:
        print(f"{case}: sync failed, see {log}")
        return False
    ok = subprocess.run([py, os.path.join(HERE, "check.py"), d], env=env, check=False).returncode == 0
    print(f"{case}: {'PASS' if ok else 'FAIL'}")
    return ok


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("out_root", nargs="?", default=os.path.join(ROOT, "test_out"))
    ap.add_argument("--cases", default=",".join(CASES))
    a = ap.parse_args()
    cases = [c for c in a.cases.split(",") if c]
    bad = [c for c in cases if c not in CASES]
    if bad:
        ap.error(f"unknown case(s): {', '.join(bad)}")
    results = [run_case(a.out_root, c) for c in cases]
    print(f"{sum(results)}/{len(results)} passed")
    sys.exit(0 if all(results) else 1)


if __name__ == "__main__":
    main()
