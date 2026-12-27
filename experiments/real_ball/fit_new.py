"""Fit the wall hits of every match as soon as it is saved. Ends when the reader has written END and every match is fitted, or after the time limit (minutes)."""
import sys, glob, os, subprocess, time
folder, log, limit = sys.argv[1], sys.argv[2], float(sys.argv[3]); here = os.path.dirname(os.path.abspath(__file__)); t0 = time.time()
while time.time() - t0 < 60 * limit:
    end = os.path.exists(log) and any(l.startswith("END") for l in open(log)); new = [f for f in sorted(glob.glob(folder + "/2026-*.npz")) if ".part" not in f and not os.path.exists(folder + "/fits/" + os.path.basename(f))]
    for f in new: print(os.path.basename(f)[8:-4], flush=True); subprocess.run([sys.executable, "-I", "-B", here + "/all_hits.py", folder + "/fits/" + os.path.basename(f), f])
    if end and not new: print("END", len(glob.glob(folder + "/fits/2026-*.npz")), f"matches fitted, {(time.time() - t0) / 60:.1f} min"); break
    time.sleep(0 if new else 5)
