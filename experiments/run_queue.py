#!/usr/bin/env python3
"""Run shell commands from a file (one per line, '#' = comment), several side by side, with a hard stop time and a battery check.
  python3 experiments/run_queue.py jobs.txt --parallel 3 --stop "2026-12-24 08:40"
A line may start with 'needs FILE :' (the job waits for this file) and 'makes FILE :' (skipped when the file exists).  At the stop time, or when
the laptop is not charging and below 30 %, all jobs of this queue are ended (first politely, after 20 s for certain); the learning scripts continue from their
last saved state when they are started again.  Lines added to the file while the queue is running are picked up; a line
'parallel N' changes the number of jobs side by side at any time."""
import argparse, os, re, signal, subprocess, time
from datetime import datetime
from pathlib import Path


def battery():
    b = next(iter(Path("/sys/class/power_supply").glob("BAT*")), None); return (int((b / "capacity").read_text()), (b / "status").read_text().strip()) if b else (100, "Full")


def end(jobs, why):
    print(f"{datetime.now():%H:%M:%S} STOP: {why}; ending {len(jobs)} running jobs", flush=True)
    for s in (signal.SIGTERM, signal.SIGKILL):
        for p, _, _ in jobs:
            try: os.killpg(p.pid, s)
            except ProcessLookupError: pass
        for _ in range(20):
            if all(p.poll() is not None for p, _, _ in jobs): return
            time.sleep(1)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("file"); ap.add_argument("--parallel", type=int, default=3); ap.add_argument("--stop", required=True); a = ap.parse_args()
    stop = datetime.strptime(a.stop, "%Y-%m-%d %H:%M"); done, running, check = set(), [], 0
    while True:
        for j in [j for j in running if j[0].poll() is not None]: running.remove(j); print(f"{datetime.now():%H:%M:%S} {'ok    ' if j[0].returncode == 0 else 'FAILED'} after {(time.time() - j[2]) / 60:.1f} min: {j[1][:110]}", flush=True)
        if datetime.now() >= stop: end(running, "stop time"); break
        if time.time() - check > 60:
            check = time.time(); c, s = battery()
            if s == "Discharging" and c < 30: end(running, f"battery {c} % and not charging"); break
        lines = [l.strip() for l in Path(a.file).read_text().splitlines() if l.strip() and not l.startswith("#")]; par = [int(l.split()[1]) for l in lines if re.fullmatch(r"parallel \d+", l)]; a.parallel = par[-1] if par else a.parallel
        lines = [l for l in lines if not re.fullmatch(r"parallel \d+", l)]; wait = [l for l in lines if l not in done]
        for l in wait:
            if len(running) >= a.parallel: break
            cmd, need, make = l, None, None
            while (m := re.match(r"(needs|makes) (\S+) : (.*)", cmd)): need, make, cmd = (m[2] if m[1] == "needs" else need), (m[2] if m[1] == "makes" else make), m[3]
            if make and Path(make).exists(): done.add(l); print(f"{datetime.now():%H:%M:%S} exists, skipped: {make}", flush=True); continue
            if need and not Path(need).exists(): continue
            done.add(l); running.append((subprocess.Popen(cmd, shell=True, start_new_session=True, executable="/bin/bash"), cmd, time.time())); print(f"{datetime.now():%H:%M:%S} start : {cmd[:140]}", flush=True)
        if not running and not [l for l in lines if l not in done]: print(f"{datetime.now():%H:%M:%S} queue finished", flush=True); break
        time.sleep(2)


if __name__ == "__main__": main()
