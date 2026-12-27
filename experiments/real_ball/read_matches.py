"""Read public RoboCup match logs while they are downloaded and keep only the moments around wall hits (nothing else is stored).

Saved is every ARRIVAL: a moving ball (faster than 0.25 m/s towards the wall) that reaches the strip next to a wall, whatever happens after it.
So the choice does not depend on the outcome. For every arrival: all ball positions, robot positions and tracked balls from 1.5 s before to 2.0 s after.

Choice of the matches (fixed before any of them was read): files up to 400 MB, random order with seed 20261225, without the match that was read first.
  test on a stored file : python3 -I read_matches.py local FILE.log.gz out.npz
  show the choice       : python3 -I read_matches.py choose LIST.json 20
  download and read     : python3 -I read_matches.py run LIST.json 20 TOKEN_FILE OUT_FOLDER STOP_MINUTES"""
import sys, os, json, time, subprocess, urllib.parse
sys.path.insert(0, "/home/haidar/.local/lib/python3.10/site-packages"); sys.path.insert(1, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import extract_ssl
from wall_hits import tracks
BACK, FORTH, SPEED, SEED, LARGEST, FIRST = 1.5, 2.0, 250.0, 20261225, 400e6, "2026-07-02_09-16_GROUP_PHASE_TIGERs_Mannheim-vs-Ri-one"


def walls_of(info):
    """axis, sign, field line, wall (mm)"""
    L, W, b = info["length"] / 2, info["width"] / 2, info["boundary"]; g = info["boundary_goal_line"] or b
    return [(0, 1, L, L + g), (0, -1, L, L + g), (1, 1, W, W + b), (1, -1, W, W + b)]


def arrivals(B, walls):
    E = []
    for c in np.unique(B[:, 1]):
        b = B[B[:, 1] == c]; b = b[np.argsort(b[:, 0], kind="stable")]; near = np.zeros(len(b), bool)
        for ax, sg, line, wall in walls: near |= sg * b[:, 2 + ax] > (line + wall) / 2
        tn = np.r_[b[near, 0], np.inf]; b = b[tn[np.searchsorted(tn, b[:, 0] - FORTH)] <= b[:, 0] + BACK]                    # only the seconds around balls next to a wall
        for r in tracks(b):
            t, P = b[r, 0], b[r, 2:4]
            for w, (ax, sg, line, wall) in enumerate(walls):
                s = sg * P[:, ax]; m = np.flatnonzero(s > (line + wall) / 2)
                if len(m) == 0: continue
                for g in np.split(m, np.flatnonzero(np.diff(m) > 1) + 1):
                    k = g[np.flatnonzero(s[g] >= s[g].max() - 4)[0]]
                    if k < 6: continue
                    v = (s[k - 1] - s[k - 6]) / (t[k - 1] - t[k - 6]); j = min(np.searchsorted(t, t[k] + 0.3), len(t))
                    if v > SPEED: E.append((t[k], w, c, s[k], v, s[k] - s[k:j].min()))
    return np.array(sorted(E)).reshape(-1, 6)


def process(src, name, dst):
    extract_ssl.IDS.clear(); extract_ssl.CAL.clear(); t0 = time.time(); B, R, K, info = extract_ssl.read_log(src); info["name"] = name
    if len(B) == 0 or "length" not in info: print(f"{name}: no ball or no field in this log"); return False
    walls = walls_of(info); E = arrivals(B, walls); ev = np.zeros(len(E), int); n = 0
    for i in range(len(E)):                                                                                                    # the same arrival, seen by two cameras, gets one number
        same = [j for j in range(max(0, i - 6), i) if E[j, 1] == E[i, 1] and E[i, 0] - E[j, 0] < 0.15]; ev[i] = ev[same[-1]] if same else n; n += not same
    out = {k: [] for k in ("balls", "robots", "tball")}; first = [E[ev == e, 0].min() for e in range(n)]; A = {"balls": B, "robots": R, "tball": K}
    for k, M in A.items():
        M = M[np.argsort(M[:, 0], kind="stable")]
        for e, t in enumerate(first): a, b = np.searchsorted(M[:, 0], [t - BACK, t + FORTH]); out[k].append(np.c_[np.full(b - a, e), M[a:b]])
        out[k] = np.concatenate(out[k]) if n else np.zeros((0, M.shape[1] + 1))
    q = K[K[:, 1] == next((i for s, i in extract_ssl.IDS.items() if "TIGERs" in s), 0)]; q = q[np.argsort(q[:, 0])]; dt = np.clip(np.diff(q[:, 0]), 0, 0.1); v = np.hypot(q[1:, 5], q[1:, 6])
    info["minutes"], info["minutes_moving"] = np.ptp(B[:, 0]) / 60, (dt * (v > 0.3)).sum() / 60; info["t_start"] = float(B[:, 0].min())
    np.savez(dst, events=np.c_[ev, E], info=np.array(json.dumps(info)), **out); back = len({e for e, d in zip(ev, E[:, 5]) if d >= 40})
    print(f"{name[8:]:62s} {info['length'] / 1000:.0f} x {info['width'] / 1000:.0f} m, {len(info['cameras'].split(','))} cam, {info['minutes']:5.1f} min, ball moving {info['minutes_moving']:4.1f} min, {n:3d} arrivals at a wall, {back:3d} came back"
          f"{'' if info['whole'] else '   NOT COMPLETE'}   ({time.time() - t0:.0f} s)", flush=True); return info["whole"]


def choose(lst, n):
    F = [(p, s) for p, s in json.load(open(lst)) if s <= LARGEST and FIRST not in p]; o = np.random.default_rng(SEED).permutation(len(F)); return [F[i] for i in o[:n]]


def run(lst, n, token, folder, minutes):
    token = open(token).read().strip(); t0 = time.time(); os.makedirs(folder, exist_ok=True); done = 0; P = choose(lst, int(n)); left = sum(s for _, s in P)
    for i, (p, s) in enumerate(P):
        name = p.split("/")[-1].replace(".log.gz", ""); dst = os.path.join(folder, name.replace("ô", "o") + ".npz")
        if os.path.exists(dst): done += 1; left -= s; continue
        power = open("/sys/class/power_supply/AC/online").read().strip() == "1"; battery = int(open("/sys/class/power_supply/BAT0/capacity").read())
        if time.time() - t0 > 60 * float(minutes) or (battery < 30 and not power): print("stopped: time limit or battery"); break
        url = f"https://seafile.tigers-mannheim.de/d/{token}/files/?" + urllib.parse.urlencode({"p": p, "dl": 1})
        c = subprocess.Popen(["curl", "-sfL", "--max-time", "1200", "-A", "research-script/1.0", url], stdout=subprocess.PIPE)
        try: ok = process(c.stdout, name, dst + ".part.npz")
        except Exception as e: ok = False; print(f"{name}: {type(e).__name__} {str(e)[:120]}", flush=True)
        c.stdout.close(); code = c.wait(); left -= s
        if ok and code == 0: os.rename(dst + ".part.npz", dst); done += 1
        else: print(f"   not used (download code {code})", flush=True); os.path.exists(dst + ".part.npz") and os.remove(dst + ".part.npz")
        print(f"   {done}/{len(P)} matches, {(time.time() - t0) / 60:.1f} min, {left / 1e9:.2f} GB left", flush=True)
    print("END", done, "of", len(P))


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "local": process(open(a[1], "rb"), os.path.basename(a[1]).replace(".log.gz", "") if len(a) < 4 else a[3], a[2])
    elif a[0] == "choose": P = choose(a[1], int(a[2])); print(f"{len(P)} matches, {sum(s for _, s in P) / 1e9:.2f} GB"); [print(f"{s / 1e6:5.0f} MB  {p.split('/')[-2]}/{p.split('/')[-1][8:-7]}") for p, s in P]
    elif a[0] == "run": run(*a[1:])
