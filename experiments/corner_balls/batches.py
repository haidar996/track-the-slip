"""Corner balls, step 1: read public match files that we have not used, in batches of at most 3 GB of internet traffic.   Rules: docs/corner_balls_design.md
  python3 -I -B batches.py plan                         which files, in which order; no internet
  python3 -I -B -u batches.py read TOKEN_FILE [GB]      ONE batch (3 GB), then it stops.  After a break start it again: finished files are kept, only the broken file starts from its beginning, the batch keeps its limit
  python3 -W ignore -B batches.py count                 corner balls so far: positions only, no filter, no forecast error
A match is read while it is downloaded (read_matches.process, unchanged).  Only the moments around the walls are stored, about 3 MB per match."""
import sys, os, re, json, time, shutil, subprocess, urllib.parse
from pathlib import Path
sys.dont_write_bytecode = True; HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]; sys.path[:0] = [str(ROOT / "experiments/review_2026-12-27"), str(ROOT / "experiments/real_ball"), "/home/haidar/.local/lib/python3.10/site-packages"]
import numpy as np
from read_matches import process
LOW, HIGH, SEED, LIMIT, DISK = 100e6, 200e6, 20261227, 3.0, 0.7e9                                    # file size (bytes), order, traffic of a batch (GB), free disk space that must stay (bytes)
EVENTS = ["2026 robocup", "2025 robocup", "2026 german-open", "2026 schubert-cup", "2025 german-open", "2025 japan-open", "2024 div-a", "2024 div-b", "2023 div-a", "2023 div-b"]      # first the two floors whose constants we know, then the newest first
OUT = ROOT / "outputs/corner_balls"; BASE = "https://seafile.tigers-mannheim.de/d/{token}/files/?"
key = lambda p: p.split("/")[-1].replace(".log.gz", "").replace("ô", "o")


def order():
    """First one file of every event (its smallest), to see whether the event can be used; then event by event, inside an event in random order."""
    used = {key(l.split(",")[2]) for l in (ROOT / "docs/real_ball_match_files.csv").read_text().split("\n")[1:] if l}; E = json.loads((ROOT / "experiments/limits_2026-12-25/events.json").read_text()); g = np.random.default_rng(SEED); first, rest = [], []
    for k in EVENTS:
        F = sorted((s, p) for p, s in E[k] if LOW <= s < HIGH and key(p) not in used)
        if F: first.append((k, F[0][1], F[0][0])); R = sorted(F[1:], key=lambda x: x[1]); rest += [(k, R[i][1], R[i][0]) for i in g.permutation(len(R))]
    P, seen = [], set()
    for x in first + rest:                                                                           # a match that the server lists twice is read once
        if key(x[1]) not in seen: seen.add(key(x[1])); P.append(x)
    return P


def load(): f = OUT / "state.json"; return json.loads(f.read_text()) if f.exists() else {"files": {}, "batch": {"number": 0, "closed": True}}
def save(S): t = OUT / "state.tmp"; t.write_text(json.dumps(S, indent=1)); os.replace(t, OUT / "state.json")


def usable(event, S):
    """An event is left out if its first file has at least 5 arrivals at a wall but fewer than 2 of them come back (no walls), or if it has no field size."""
    f = next((S["files"].get(key(p)) for k, p, _ in order() if k == event), None); return f is None or not f.get("done") or not (f.get("damaged") or (f["arrivals"] >= 5 and f["back"] < 2))


def problem():
    P = "/sys/class/power_supply/"; power = open(P + "AC/online").read().strip() == "1"; battery = int(open(P + "BAT0/capacity").read())
    return "battery below 30 % and no power" if battery < 30 and not power else "less than 0.7 GB free on the disk" if shutil.disk_usage(OUT).free < DISK else None


def read(token, gb=LIMIT):
    OUT.mkdir(parents=True, exist_ok=True); token, limit, S, t0, broken = Path(token).read_text().strip(), float(gb) * 1e9, load(), time.time(), 0; B = S["batch"]
    if B["closed"]: B = S["batch"] = {"number": B["number"] + 1, "closed": False, "spent": 0}
    B["spent"] += B.pop("open", 0)                                                                   # the last run died inside a file: its whole size counts, so the limit is never passed
    print(f"batch {B['number']}: at most {limit / 1e9:.1f} GB, {B['spent'] / 1e9:.2f} GB of it already used", flush=True); full = False
    for k, p, s in order():
        n = key(p); f = S["files"].setdefault(n, {"event": k, "path": p, "bytes": s})
        if f.get("done") or not usable(k, S): continue
        if B["spent"] + s > limit: full = True; break
        why = problem()
        if why: print("stopped:", why, flush=True); break
        B["open"] = s; save(S); part = OUT / f"{n}.part.npz"
        c = subprocess.Popen(["curl", "-sfL", "--max-time", "3600", "--speed-limit", "20000", "--speed-time", "120", "-A", "research-script/1.0", "-w", "%{stderr}%{size_download}", BASE.format(token=token) + urllib.parse.urlencode({"p": p, "dl": 1})], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        try: ok = process(c.stdout, n, str(part))
        except Exception as e: ok = False; print(f"{n}: {type(e).__name__} {str(e)[:120]}", flush=True)
        c.stdout.close(); code = c.wait(); got = re.findall(rb"\d+", c.stderr.read()); B.pop("open"); B["spent"] += int(got[-1]) if got else s
        if code == 0 and ok: os.replace(part, OUT / f"{n}.npz"); E = np.load(OUT / f"{n}.npz")["events"]; f |= {"done": True, "batch": B["number"], "arrivals": len(np.unique(E[:, 0])), "back": len(np.unique(E[E[:, 6] >= 40, 0]))}; broken = 0
        else:
            part.unlink(missing_ok=True); print(f"   not used (download code {code})", flush=True)
            if code == 0:                                                                            # complete download, but the file cannot be read: damaged if it happens twice
                f["bad"] = f.get("bad", 0) + 1
                if f["bad"] >= 2: f |= {"done": True, "damaged": True, "batch": B["number"], "arrivals": 0, "back": 0}
            else: broken += 1
        save(S); done = sum(bool(x.get("done")) for x in S["files"].values()); print(f"   batch {B['number']}: {B['spent'] / 1e9:.2f} of {limit / 1e9:.1f} GB used, {done} files done, {(time.time() - t0) / 60:.0f} min", flush=True)
        if broken >= 2: print("stopped: two broken downloads one after the other (internet line?)", flush=True); break
    else: full = True
    B["closed"] = full; save(S); left = [s for k, p, s in order() if not S["files"].get(key(p), {}).get("done") and usable(k, S)]
    print(f"{'END of' if full else 'NOT finished:'} batch {B['number']}, {B['spent'] / 1e9:.2f} GB used; still to read: {len(left)} files, {sum(left) / 1e9:.1f} GB")


def count(folder=OUT):
    import corner_balls as C, glob
    T, S = {}, load()["files"]
    for f in sorted(glob.glob(str(folder / "20*.npz"))):
        if ".part." in f: continue
        z, info, n, P = C.pairs(f); name = os.path.basename(f)[:-4]; t = T.setdefault(S.get(name, {}).get("event", name[:4]), np.zeros(5, int)); t[:2] += 1, n
        for gap, v1, v2, wa, wb, ea in P: ok = C.rules(z, info, gap, v1, wa, wb, ea) == []; t[2:] += 1, ok, ok and min(C.slip_left(y, v1, v2, gap) for y in C.NUM) > C.SLIDES
    print(f"{'event':20s} files  arrivals  pairs of walls within {C.GAP} s  usable  corner balls (it still slides at wall 2 with the constants of both years)")
    for k, t in [*T.items(), ("all", sum(T.values()))] if T else []: print(f"{k:20s} {t[0]:5d} {t[1]:9d} {t[2]:12d} {t[3]:20d} {t[4]:8d}")
    return sum(T.values()) if T else None


def plan():
    P = order(); S = load()["files"]; print(f"{len(P)} files, {sum(s for *_, s in P) / 1e9:.1f} GB")
    for k in EVENTS: G = [s for e, _, s in P if e == k]; print(f"   {k:18s} {len(G):3d} files {sum(G) / 1e9:5.1f} GB")
    B = [[]]
    for k, p, s in P:
        if sum(x for _, x in B[-1]) + s > LIMIT * 1e9: B.append([])
        B[-1].append((k, s))
    for i, G in enumerate(B): print(f"   batch {i + 1}: {len(G)} files, {sum(s for _, s in G) / 1e9:.2f} GB")


if __name__ == "__main__": a = sys.argv[1:]; dict(plan=plan, read=read, count=count)[a[0]](*a[1:])
