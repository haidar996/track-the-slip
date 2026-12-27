#!/usr/bin/env python3
"""Step 4: ALL methods on the same launches, the same scored frames and with the same error (the definition of slipkf.make_data: every 6th frame, at
least 0.1 s after the first detection, true speed >= 0.05 m/s; error of a launch = RMS over its scored frames).

  filters     the 8 filters of step 3 (start with the lowest training error)                     outputs/step3/<set>_<condition>
  opponents   cv, imm, imm+mu (same learning procedure)                                          outputs/step3_opponents/<set>_<condition>
  gru         GRU forecaster, 3 seeds, one model for all conditions (+1500: 1500 more launches)   outputs/gru_<physics>_s<seed>.pt
  knet        KalmanNet, 3 seeds, trained until the validation error stops falling (at most 400 epochs)   outputs/knet_long/<set>_<condition>_s<seed>.pt
  knet60      KalmanNet as in the first paper plan (at most 60 epochs; often stopped too early)  outputs/knet_<condition><suffix>.pt
  res(...)    residual learner on roll+mu or slip+mu, 3 seeds                                    outputs/step4_residual
Learned on --train, tested on the launches of --test (development-test part; --part val for choices).  Methods that are not there yet are left out.
Test set D (pooltool, no arm, detections from step_9f_make_d_records.py): only launches that never come near the arm box, in which all methods believe.
Dr = the same launches of D with detections from rendered pictures (step_9c_render_truth.py), a check of the computed detections.
  python3 experiments/step_11e_evaluate_all.py --train B --test C [--part test|val] [--conds ...] [--workers 1]
  python3 experiments/step_11e_evaluate_all.py --check       the batch versions of GRU and KalmanNet against the online classes and earlier results
Output: outputs/step4/<train>_<test>_<part>.json   {condition: {method: [seed][launch][0.2, 0.5, 1.0 s] in mm}}"""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ.setdefault(v, "1")
os.environ.update(GRU_BOX="xform", GRU_RESID="0", ARM="", PHYSICS="matched")          # only code is imported; the files are chosen below
import argparse, json, math, sys, warnings
from pathlib import Path
import numpy as np
root = Path(__file__).resolve().parents[1]; sys.path[:0] = [str(root), str(root / "experiments")]
ARGV, sys.argv = sys.argv[1:], sys.argv[:1]; warnings.filterwarnings("ignore", message=".*requires_grad.*")
import torch
import immkf as I, step_10b_learn as L, step_11f_residual as R, step_8b_gru_forecaster as G
from estimators import knet
K, OPP, PHYS, SFX = L.K, {"cv": True, "imm": False, "imm+mu": False}, dict(A="matched", B="mismatch", C="sim_c"), dict(A="", B="_mismatch", C="_sim_c")
L.SETS.update(D="raw_60hz_d_dev_computed", Dr="raw_60hz_d_dev")   # D: computed detections (step_9f); Dr: the same launches from rendered pictures (step_9c)
ORDER = ["cv", "imm", "imm+mu", *L.FILTERS, "gru", "gru+1500", "knet60", "knet", "res(roll+mu)", "res(slip+mu)"]; torch.set_num_threads(1)


def launch_error(F, D):
    """RMS error (mm) of every launch from forecast positions F (blocks, 3, 2)."""
    e = ((F - D["tg"]) ** 2).sum(-1) * D["ok"]; out = np.full((D["n"], F.shape[1]), np.nan)
    for l in range(D["n"]): n, q = int(D["nb"][l]), D["off"][l] // 6; c = D["count"][l]; out[l] = np.where(c > 0, 1000 * np.sqrt(e[q:q + n].sum(0) / np.maximum(c, 1)), np.nan)
    return out


def blocks(D):
    """Launch number and frame number of every block."""
    return np.concatenate([np.full(n, l) for l, n in enumerate(D["nb"])]), np.concatenate([6 * np.arange(n) for n in D["nb"]])


def last_seen(recs):
    """Position of the last new detection at every frame (T, 2) per launch; a repeated detection is not new."""
    out = []
    for r in recs:
        P, p, old = np.zeros((len(r["valid"]), 2)), np.zeros(2), None
        for k, (z, v) in enumerate(zip(r["xy"], r["valid"])):
            if v and not (old is not None and (z == old).all()): p = z
            if v: old = z
            P[k] = p
        out.append(P)
    return np.stack(out)


def gru(path, recs, D):
    c = torch.load(path, weights_only=False); net = G.Net(); net.load_state_dict(c["state"]); X = np.stack([(G.build(r["xy"], r["valid"], r["true_xy"], r["true_v"], G.BOX, r["t_capture"])[0] - c["mu"]) / c["sd"] for r in recs])
    with torch.no_grad(): Y = net(torch.from_numpy(X.astype(np.float32)))[0].numpy().astype(float)
    l, k = blocks(D); C = np.concatenate([np.zeros((len(l), 1, 2)), Y[l, k].reshape(-1, 6, 2)], 1); knots = np.r_[0.0, G.HZ]; t = D["tau"][:, None] + np.array(L.HS3); j = np.clip(np.searchsorted(knots, t, side="right") - 1, 0, 5); a = ((t - knots[j]) / (knots[j + 1] - knots[j]))[..., None]; i = np.arange(len(l))[:, None]
    return last_seen(recs)[l, k][:, None] + C[i, j] * (1 - a) + C[i, j + 1] * a                      # straight lines between the horizons, the last one goes on


@torch.no_grad()
def kalmannet(path, c, E, recs, D, max_h=0.005):
    """The filter loop of estimators.knet.run_batch without gradients, for all launches at once; forecasts from the states at the scored frames."""
    net = knet.GainNet().double(); net.load_state_dict(torch.load(path, map_location="cpu")); d64 = torch.float64; B, geo = len(recs), (1.22, R.BOX); t = recs[0]["t_capture"]; Z = torch.as_tensor(np.stack([np.nan_to_num(r["xy"], nan=0.0) for r in recs])); V = torch.as_tensor(np.stack([r["valid"] for r in recs])); w = torch.where
    S = torch.zeros(B, 4, dtype=d64); hdn = torch.zeros(B, net.gru.hidden_size, dtype=d64); ready = torch.zeros(B, dtype=torch.bool); last = torch.full((B, 2), math.nan, dtype=d64); Sp, ds, yp, tv = S.clone(), S.clone(), torch.zeros(B, 2, dtype=d64), torch.zeros(B, dtype=d64); keep = []
    for k in range(6 * int(D["nb"].max()) - 5):
        z, v = Z[:, k], V[:, k]; same = v & (z == last).all(1); last = w(v[:, None], z, last); v = v & ~same; bounce = torch.zeros(B, dtype=torch.bool)
        if k:
            dt = float(t[k] - t[k - 1]); n = max(1, math.ceil(dt / max_h - 1e-9)); N = S
            for _ in range(n): N, b = knet.propagate_t(N, dt / n, c, E, *geo); bounce |= b
            S = w(ready[:, None], N, S)
        upd, new = (v & ready)[:, None], (v & ~ready)[:, None]
        if upd.any(): y = z - S[:, :2]; gain, hn = net(knet.features(y, S - Sp, ds, yp, float(t[k]) - tv, bounce), hdn); N = S + torch.einsum("bij,bj->bi", gain, y); ds, S, hdn, yp, Sp = w(upd, N - S, ds), w(upd, N, S), w(upd, hn, hdn), w(upd, y, yp), w(upd, N, Sp)
        S = w(new, torch.cat([z, torch.zeros(B, 2, dtype=d64)], 1), S); Sp = w(new, S, Sp); tv = w(v, torch.full_like(tv, float(t[k])), tv); ready = ready | v
        if k % 6 == 0: keep.append(S)
    l, k = blocks(D); s = torch.stack(keep)[torch.as_tensor(k // 6), torch.as_tensor(l)]; assert np.ptp(D["tau"]) < 1e-9; s = knet.forecast_t(s, float(D["tau"][0]), c, E, *geo); F, h0 = [], 0.0
    for h in L.HS3: s = knet.forecast_t(s, round(h - h0, 9), c, E, *geo); h0 = h; F.append(s[:, :2].numpy())
    return np.stack(F, 1)


def files(train, cond, m):
    """Files of the learned method m (one per seed), only when all 3 seeds are there."""
    o = root / "outputs"; s = lambda k: f"_s{k}" if k else ""
    P = dict(gru=[o / f"gru_{PHYS[train]}_s{k}.pt" for k in range(3)], knet60=[o / f"knet_{cond}{SFX[train]}{s(k)}.pt" for k in range(3)], knet=[o / "knet_long" / f"{train}_{cond}_s{k}.pt" for k in range(3)]); P["gru+1500"] = [o / f"gru_{PHYS[train]}_x1500_s{k}.pt" for k in range(3)]
    for b in ("roll+mu", "slip+mu"): P[f"res({b})"] = [o / "step4_residual" / f"{train}_{cond}_{b}_s{k}.pt" for k in range(3)]
    return P[m] if all(p.exists() for p in P[m]) else []


def knet_law(train, cond, m, k):
    """Training record of KalmanNet run k: deceleration c and restitution E of its motion law, validation error."""
    o = root / "outputs"; q = json.loads((o / "knet_long" / f"{train}_{cond}_s{k}.json").read_text()) if m == "knet" else json.loads((o / f"knet_train{SFX[train]}.json").read_text())[cond + (f"_s{k}" if k else "")]; return q["c"], q["E"], q["val_h05_mm"]


def learned_filter(train, cond, f):
    J = [json.loads(p.read_text()) for p in sorted((root / "outputs" / ("step3_opponents" if f in OPP else "step3") / f"{train}_{cond}").glob(f"{f}_s?.json"))]
    return min(J, key=lambda r: r["train_error"])["numbers"] if len(J) >= 3 else None


def evaluate(train, cond, recs, only=None):
    """{method: [seed][launch][horizon]} in mm for the camera records recs of one condition."""
    D = K.make_data(recs, L.HS3, L.prepare); out = {}
    for m in only or ORDER:
        if m in L.FILTERS or m in OPP:
            q = learned_filter(train, cond, m)
            if q: out[m] = [1000 * (I.launch_rms(q, D, L.GEO, OPP[m]) if m in OPP else K.launch_rms(q, D, L.GEO, L.FILTERS[m][0]))]
        elif m.startswith("knet"): out[m] = [launch_error(kalmannet(p, *knet_law(train, cond, m, k)[:2], recs, D), D) for k, p in enumerate(files(train, cond, m))]
        elif m.startswith("gru"): out[m] = [launch_error(gru(p, recs, D), D) for p in files(train, cond, m)]
        else: out[m] = [launch_error(R.predict(p, recs, D)[0], D) for p in files(train, cond, m)]
    return {m: e for m, e in out.items() if len(e)}


def check():
    """Batch versions against the online classes (forecast by forecast) and against the validation errors saved by the training scripts."""
    ids = L.SPLIT["val"][20:26]
    for cond in ("all_real", "dropout_silent_noisy"):
        rec = R.records("B", cond, ids); D = K.make_data(rec, L.HS3, L.prepare); l, k = blocks(D); c, E, _ = knet_law("B", cond, "knet", 0); gp, kp = files("B", cond, "gru")[0], files("B", cond, "knet")[0]
        for name, F, make in (("GRU", gru(gp, rec, D), lambda: G.GRUForecaster(torch.load(gp, weights_only=False))), ("KalmanNet", kalmannet(kp, c, E, rec, D), lambda: knet.KNet(kp, c, E, 1.22, R.BOX))):
            worst = 0.0; est = make()
            for n, r in enumerate(rec):
                est.reset(); q0 = D["off"][n] // 6
                for i in range(6 * int(D["nb"][n]) - 5):
                    est.update(float(r["t_capture"][i]), r["xy"][i], bool(r["valid"][i])); q = q0 + i // 6
                    if i % 6 == 0 and D["ok"][q].any(): f = np.array([est.forecast(D["tau"][q] + h)[:2] for h in L.HS3]); worst = max(worst, np.abs(f - F[q])[D["ok"][q] > 0].max())
            print(f"  {name}, {cond}: {len(ids)} launches, largest difference between batch and online forecast {1000 * worst:.1e} mm", flush=True)
    for cond in ("ideal", "dropout_silent_noisy"):
        rec = R.records("B", cond, L.SPLIT["val"])
        for m in ("knet60", "knet"): e = np.nanmean(evaluate("B", cond, rec, [m])[m][0][:, 1]); print(f"  {m} {cond}: validation error {e:.3f} mm, saved by the training script {knet_law('B', cond, m, 0)[2]:.3f} mm", flush=True)


def test_ids(s, part): return [i for i in L.SPLIT[part] if s not in ("D", "Dr") or i in json.loads((root / "outputs/raw_60hz_d_dev_computed/free_of_box.json").read_text())]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--train", default="B"); ap.add_argument("--test", default="C"); ap.add_argument("--part", default="test"); ap.add_argument("--conds", default=",".join(L.CONDS)); ap.add_argument("--check", action="store_true"); a = ap.parse_args(ARGV)
    if a.check: return check()
    p = root / "outputs" / "step4" / f"{a.train}_{a.test}_{a.part}.json"; p.parent.mkdir(exist_ok=True); out = json.loads(p.read_text()) if p.exists() else dict(train=a.train, test=a.test, part=a.part, ids=test_ids(a.test, a.part), conditions={})
    for c in a.conds.split(","):
        E = evaluate(a.train, c, R.records(a.test, c, test_ids(a.test, a.part))); out["conditions"][c] = {m: [np.round(x, 6).tolist() for x in e] for m, e in E.items()}; print(f"{a.train} -> {a.test} {c}: " + ", ".join(f"{m} {np.nanmean([x[:, 1] for x in e]):.1f}" for m, e in E.items()), flush=True)
        p.write_text(json.dumps(out))


if __name__ == "__main__": main()
