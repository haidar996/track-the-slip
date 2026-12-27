#!/usr/bin/env python3
"""Steps 5 and 6: the learning of step_10b_learn.py with ONE thing changed.  Learned on simulator B, tested on B and C (table).
  n25 n50 n100   only 25 / 50 / 100 training launches; 5 different random subsets, generic start values each time
  nll            goal = likelihood of the detections (the usual way to tune a Kalman filter)        3 starts, lowest training goal
  now h0.2 h1.0  goal = error at the arrival time / 0.2 s / 1.0 s ahead, instead of 0.5 s ahead     3 starts, lowest training goal
  mixed          one set of numbers for all 5 camera conditions: every launch is seen by one random condition   3 starts
Usage: python3 experiments/step_13b_learn_variants.py <kind,...> [--conds all_real,ideal] [--filters roll+mu,slip+mu] [--threads 1]
       python3 experiments/step_13b_learn_variants.py check        exact gradient of the likelihood against differences
       python3 experiments/step_13b_learn_variants.py table        errors at 0.5 s on the development-test launches of B and C
Output: outputs/step6_learn/<kind>/B_<condition>/<filter>_s<start>.json"""
import argparse, ctypes, hashlib, json, os, subprocess, sys, time
from pathlib import Path
from types import SimpleNamespace
import numpy as np
root = Path(__file__).resolve().parents[1]; sys.path[:0] = [str(root), str(root / "experiments")]
import step_10b_learn as L, slipkf as K
from step_10c_table import boot
OUT, GOAL = root / "outputs" / "step6_learn", {"now": 0.001, "h0.2": 0.2, "h1.0": 1.0}; _p = K._p


def core():
    src = root / "slipkf_nll.cpp"; h = hashlib.sha1(src.read_bytes() + (root / "slipkf_core.cpp").read_bytes() + " ".join(K.FLAGS).encode()).hexdigest()[:12]; so = root / "outputs" / "build" / f"slipkf_nll_{h}.so"
    if not so.exists(): tmp = so.with_suffix(f".tmp{os.getpid()}"); subprocess.run(["g++", *K.FLAGS, "-o", str(tmp), str(src)], check=True); tmp.rename(so)
    return ctypes.CDLL(str(so))


def nll(th, act, D, slip, ids, threads):
    """Likelihood goal per detection of every launch, and its derivatives with respect to the numbers act."""
    if not hasattr(nll, "c"): nll.c = core()
    ids = np.arange(D["n"], dtype=np.int32) if ids is None else np.ascontiguousarray(ids, np.int32); ids = ids[D["nb"][ids] > 0]; t = K._th(th); a = np.ascontiguousarray(act, np.int32); e = np.zeros(len(ids)); de = np.zeros((len(ids), len(a)))
    assert nll.c.slipkf_nll(len(ids), _p(ids), *(_p(D[k]) for k in ("nb", "off", "k2", "z12", "dt12", "z", "use", "dt")), _p(t), _p(L.GEO), int(slip), len(a), _p(a), _p(e), _p(de), threads) == 0
    n = np.array([max(1, int(D["use"][D["off"][i] + D["k2"][i] + 1: D["off"][i] + 6 * D["nb"][i]].sum())) for i in ids]); return e / n, de / n[:, None]


def nll_loss_grad(vec, on, D, geo, slip, nsub=1, ids=None, threads=1, scale=0.01):
    """Same form as slipkf.loss_grad; the factor 0.01 brings the gradient to the size of the metre goals (so the same clipping applies)."""
    th = K.to_params(vec, on); act = np.flatnonzero(on); e, de = nll(th, act, D, slip, ids, threads); out = np.zeros(len(K.NAMES)); out[act] = scale * de.mean(0) * np.where(K.LOG[act], K._th(th)[act], 1.0); return scale * e.mean(), out


def merge(P):
    """Several slipkf data sets one behind the other."""
    o = np.cumsum([0] + [6 * int(d["nb"].sum()) for d in P])[:-1]; D = dict(n=sum(d["n"] for d in P), hs=P[0]["hs"], off=np.concatenate([d["off"] + q for d, q in zip(P, o)]).astype(np.int32)); D.update({k: np.concatenate([d[k] for d in P]) for k in ("count", "nb", "k2", "z12", "dt12", "z", "use", "dt", "ok", "tg", "tau")}); return D


def data(s, cond, tr, h):
    ids = list(tr) + L.SPLIT["val"]; rec = lambda c, I: [L.apply_condition(L.CAM, np.load(root / "outputs" / L.SETS[s] / f"launch_{i:04d}.npz"), L.CONDITIONS[c], 1000 + i) for i in I]
    if cond != "mixed": return K.make_data(rec(cond, ids), (h,), L.prepare), np.arange(len(tr)), np.arange(len(tr), len(ids))
    c = np.random.default_rng([L.SEED, 5]).integers(0, 5, len(ids)); P, pos = [], []
    for j, name in enumerate(L.CONDS): q = np.flatnonzero(c == j); P.append(K.make_data(rec(name, [ids[i] for i in q]), (h,), L.prepare)); pos.append(q)
    where = np.argsort(np.concatenate(pos)); return merge(P), where[:len(tr)], where[len(tr):]


def learn(kind, cond, filters, threads):
    few = int(kind[1:]) if kind[0] == "n" and kind[1:].isdigit() else None; out = OUT / kind / f"B_{cond}"; out.mkdir(parents=True, exist_ok=True); full = [int(i) for i in np.random.default_rng(L.SEED).permutation(L.SPLIT["train"])]; L.BATCH = min(70, few or 70); D = None
    for j in range(5 if few else 3):
        for f in filters:
            p = out / f"{f}_s{j}.json"
            if p.exists(): continue
            tr = [int(i) for i in np.random.default_rng([L.SEED, 9, j]).permutation(L.SPLIT["train"])[:few]] if few else full
            if D is None or few: D = data("B", cond, tr, GOAL.get(kind, 0.5))
            if kind == "nll": L.K = SimpleNamespace(**{k: getattr(K, k) for k in ("NAMES", "active", "launch_rms", "to_params")}, SPEC=K.SPEC, loss_grad=nll_loss_grad)
            t = time.time(); v, on, r = L.learn(*D, f, 0 if few else j, 200, 0.08, threads); th = K.to_params(v, on)
            if kind == "nll": r["train_error"] = nll_loss_grad(v, on, D[0], L.GEO, L.FILTERS[f][0], ids=D[1], threads=threads)[0]
            r.update(kind=kind, set="B", cond=cond, filter=f, start=j, seconds=time.time() - t, numbers={k: float(th[k]) for k, o in zip(K.NAMES, on) if o}); q = p.with_suffix(".tmp"); q.write_text(json.dumps(r)); q.rename(p)
            print(f"[{kind} B {cond}] {f} s{j}: goal on training launches {r['train_error']:.4f}, validation {1000 * r['val'][0][1]:.1f} -> {1000 * r['val'][-1][1]:.1f} mm, at bound {r['at_bound']}, {r['seconds']:.0f} s", flush=True)


def check():
    D, tr, va = data("B", "dropout_silent_noisy", L.SPLIT["train"][100:120], 0.5)
    for slip in (False, True):
        on = np.isin(K.NAMES, K.active(slip, True, True)); v = K.to_vec(dict(K.default(slip, True, True), beta=.02, k=.05)); g = nll_loss_grad(v, on, D, L.GEO, slip, ids=tr)[1]; n = np.array([(nll_loss_grad(v + 1e-6 * d, on, D, L.GEO, slip, ids=tr)[0] - nll_loss_grad(v - 1e-6 * d, on, D, L.GEO, slip, ids=tr)[0]) / 2e-6 for d in np.eye(len(v))[on]])
        print(f"  {'slip' if slip else 'roll'}: {len(tr)} launches x {on.sum()} numbers, gradient length {np.linalg.norm(g):.4f}, largest entry {np.abs(g).max():.4f}, largest difference to numerical derivatives {np.abs(g[on] - n).max():.1e}")


def table():
    from step_10d_transfer import data as test, pick
    kinds = ["n25", "n50", "n100", "nll", "now", "h0.2", "h1.0", "mixed"]; T = {(s, c): test(s, c, "test") for s in "BC" for c in L.CONDS}
    for s in "BC":
        print(f"\nLearned on B, tested on {s} (development-test): 0.5 s error in mm; n = mean and spread (standard deviation) of 5 subsets; last column slip+mu - roll+mu [95 %]")
        for c in L.CONDS:
            err = lambda q, f: 1000 * K.launch_rms(q, T[s, c], L.GEO, L.FILTERS[f][0])[:, 1]; rows = [("standard (350, 0.5 s)", {f: [err(pick("B", c, f)["numbers"], f)] for f in ("roll+mu", "slip+mu")})]
            for k in kinds:
                J = {f: [json.loads(p.read_text()) for p in sorted((OUT / k / f"B_{'mixed' if k == 'mixed' else c}").glob(f"{f}_s?.json"))] for f in ("roll+mu", "slip+mu")}
                if all(len(x) == (5 if k[0] == "n" and k != "nll" and k != "now" else 3) for x in J.values()): rows.append((k, {f: [err(r["numbers"], f) for r in (x if k in ("n25", "n50", "n100") else [min(x, key=lambda r: r["train_error"])])] for f, x in J.items()}))
            for name, e in rows: a, b = (np.nanmean(np.array(e[f]), 0) for f in ("roll+mu", "slip+mu")); m = [np.nanmean(np.array(e[f]), 1) for f in ("roll+mu", "slip+mu")]; d = boot(b - a); print(f"  {c:21s} {name:22s} roll+mu {m[0].mean():5.1f}{f' +-{m[0].std(ddof=1):.1f}' if len(m[0]) > 1 else '':7s}  slip+mu {m[1].mean():5.1f}{f' +-{m[1].std(ddof=1):.1f}' if len(m[1]) > 1 else '':7s}  {d[0]:+.1f} [{d[1]:+.1f}, {d[2]:+.1f}]")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("what"); ap.add_argument("--conds", default="all_real,ideal"); ap.add_argument("--filters", default="roll+mu,slip+mu"); ap.add_argument("--threads", type=int, default=1); a = ap.parse_args()
    if a.what in ("check", "table"): dict(check=check, table=table)[a.what]()
    else: [learn(k, c, a.filters.split(","), a.threads) for k in a.what.split(",") for c in (["mixed"] if k == "mixed" else a.conds.split(","))]
