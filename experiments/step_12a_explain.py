#!/usr/bin/env python3
"""Step 5: why is the slip filter better?  Development-test launches of simulator C, which records the true spin.
  parts   0.5 s error split by what the ball does: sliding or rolling now, and bounce ahead (within 0.5 s) or not.
  spin    velocity of the contact point (0 = rolling) estimated by the filter against the truth; the rolling filter assumes 0.
  numbers error when ONE learned number is changed (halved / doubled, restitution -0.1 / +0.1), and the curve for the wall friction.
  perfect how good are the two motion laws when position, velocity and spin are perfectly known?  True constants of every launch or learned ones.
  restitution   what could the TRUE restitution of every launch bring at most, and how much of it does the adaptive filter get?  Learned and tested on A, B and C.
Usage: python3 experiments/step_12a_explain.py parts|spin|numbers|perfect|restitution [--train B] [--conds ideal,all_real]"""
import argparse, ctypes, math, sys
from pathlib import Path
import numpy as np
root = Path(__file__).resolve().parents[1]; sys.path[:0] = [str(root), str(root / "experiments")]
import step_11f_residual as R
from step_10c_table import boot
L, K, RAD, SLIDE = R.L, R.K, 0.03, 0.05                                     # ball radius (m); contact speed above which the ball counts as sliding (m/s)


def load(cond, part="test", s="C"):
    ids = L.SPLIT[part]; rec = R.records(s, cond, ids); raw = [np.load(root / "outputs" / L.SETS[s] / f"launch_{i:04d}.npz") for i in ids]; D = K.make_data(rec, L.HS3, L.prepare)
    l = np.concatenate([np.full(n, i) for i, n in enumerate(D["nb"])]); k = np.concatenate([6 * np.arange(n) for n in D["nb"]]); t = rec[0]["t_capture"][k]; ta = t + D["tau"]
    return rec, raw, D, l, t, ta


def truth(raw, l, t):
    """True velocity and contact velocity u = v + spin x (centre -> contact) at the times t (one per block)."""
    v, u = np.zeros((len(l), 2)), np.zeros((len(l), 2))
    for i, r in enumerate(raw):
        q = l == i; T = r["t_phys"]; w = r["spin"] * RAD; V = r["vel"]; v[q] = np.stack([np.interp(t[q], T, V[:, j]) for j in (0, 1)], 1); u[q] = np.stack([np.interp(t[q], T, V[:, 0] - w[:, 1]), np.interp(t[q], T, V[:, 1] + w[:, 0])], 1)
    return v, u


def ahead(raw, l, ta, h=0.5):
    """Number of bounces in (ta, ta + h], and time since the last bounce or launch."""
    n, since = np.zeros(len(l), int), np.zeros(len(l))
    for i, r in enumerate(raw):
        q = np.flatnonzero(l == i); b = r["bounces"][:, 0] if len(r["bounces"]) else np.zeros(0); n[q] = [((b > x) & (b <= x + h)).sum() for x in ta[q]]; since[q] = [x - max([0.0, *b[b <= x]]) for x in ta[q]]
    return n, since


def by_launch(x, l, mask, n):
    """Mean of x over the masked blocks of every launch (nan if none)."""
    c = np.bincount(l[mask], minlength=n); return np.where(c > 0, np.bincount(l[mask], x[mask], n) / np.maximum(c, 1), np.nan)


def parts(a):
    for cond in a.conds.split(","):
        rec, raw, D, l, t, ta = load(cond); ok = D["ok"][:, 1] > 0; _, u = truth(raw, l, ta); n, since = ahead(raw, l, ta); slide = np.hypot(*u.T) > SLIDE; E = {}
        for f in ("roll+mu", "slip+mu"): F = R.trace(R.pick(a.train, cond, f)["numbers"], L.FILTERS[f][0], rec, D)[1]; E[f] = 1000 * np.hypot(*(F[:, 1] - D["tg"][:, 1]).T)
        print(f"\nLearned on {a.train}, tested on C, {cond}: 0.5 s error in mm, mean over frames; difference slip - roll [95 % interval over launches]; share of the total gain")
        gain = (E["roll+mu"] ** 2 - E["slip+mu"] ** 2)[ok].sum()
        for name, m in (("all frames", ok), ("rolling now, no bounce ahead", ok & ~slide & (n == 0)), ("sliding now, no bounce ahead", ok & slide & (n == 0)), ("rolling now, bounce ahead", ok & ~slide & (n > 0)), ("sliding now, bounce ahead", ok & slide & (n > 0)),
                        ("  since last bounce or launch < 0.3 s", ok & (since < .3)), ("  0.3 - 1 s", ok & (since >= .3) & (since < 1)), ("  > 1 s", ok & (since >= 1))):
            d = E["slip+mu"] - E["roll+mu"]; g = np.random.default_rng(1); S = np.bincount(l[m], d[m], len(rec)); N = np.bincount(l[m], minlength=len(rec)); i = g.integers(0, len(rec), (5000, len(rec))); b = S[i].sum(1) / np.maximum(N[i].sum(1), 1); lo, hi = np.percentile(b, (2.5, 97.5))
            print(f"  {name:38s} {100 * m.sum() / ok.sum():5.1f} % of frames   roll+mu {E['roll+mu'][m].mean():6.1f}   slip+mu {E['slip+mu'][m].mean():6.1f}   {d[m].mean():+6.1f} [{lo:+.1f}, {hi:+.1f}]   gain {100 * (E['roll+mu'] ** 2 - E['slip+mu'] ** 2)[m].sum() / gain:4.0f} %", flush=True)


def spin(a):
    for cond in a.conds.split(","):
        rec, raw, D, l, t, ta = load(cond); ok = D["ok"][:, 1] > 0; v, u = truth(raw, l, t); _, since = ahead(raw, l, t); X, _ = R.trace(R.pick(a.train, cond, "slip+mu")["numbers"], True, rec, D); e = X[:, 4:6]; sp = np.hypot(*u.T); first = np.array([len(raw[i]["bounces"]) == 0 or x < raw[i]["bounces"][0, 0] for i, x in zip(l, t)])
        print(f"\nLearned on {a.train}, tested on C, {cond}: contact velocity, estimate against truth (m/s); 'assume rolling' = the error of a filter that always takes 0")
        for name, m in (("all scored frames", ok), ("sliding (truth > 0.05 m/s)", ok & (sp > SLIDE)), ("  after the launch, before any bounce", ok & (sp > SLIDE) & first), ("  after a bounce", ok & (sp > SLIDE) & ~first), ("  < 0.1 s after a bounce", ok & (sp > SLIDE) & ~first & (since < .1)), ("  0.1 - 0.3 s after a bounce", ok & (sp > SLIDE) & ~first & (since >= .1) & (since < .3)), ("rolling (truth < 0.05 m/s)", ok & (sp <= SLIDE))):
            if m.sum() < 5: print(f"  {name:40s} {m.sum()} frames"); continue
            r = lambda x: np.sqrt((x[m] ** 2).sum(1).mean()); c = np.corrcoef(np.r_[e[m, 0], e[m, 1]], np.r_[u[m, 0], u[m, 1]])[0, 1]; tail = "" if name.startswith("rolling") else f"explained {100 * (1 - (r(e - u) / r(u)) ** 2):3.0f} %   correlation {c:.2f}"
            print(f"  {name:40s} {m.sum():5d} frames   assume rolling {r(u):.3f}   filter {r(e - u):.3f}   {tail}", flush=True)


def numbers(a):
    for cond in a.conds.split(","):
        rec, raw, D, *_ = load(cond); q = R.pick(a.train, cond, "slip+mu")["numbers"]; err = lambda th: 1000 * K.launch_rms(th, D, L.GEO, True, threads=2)[:, 1]; e0 = err(q); print(f"\nLearned on {a.train}, tested on C, {cond}: slip+mu {np.nanmean(e0):.1f} mm; change of the 0.5 s error when one number is changed")
        for n in ("a0", "k", "mu_s", "mu_w", "e_wall", "e_arm", "beta", "s0", "s_m", "sig_b", "sig_w", "q", "q_w", "sigma", "s_l", "q_mu"):
            v = [q[n] - .1, q[n] + .1] if n.startswith("e_") else [q[n] / 2, q[n] * 2]; d = [boot(err(dict(q, **{n: min(x, .99) if n.startswith("e_") else x})) - e0) for x in v]; print(f"  {n:7s} {q[n]:8.4f} -> {v[0]:8.4f}: {d[0][0]:+5.1f} [{d[0][1]:+.1f}, {d[0][2]:+.1f}]    -> {v[1]:8.4f}: {d[1][0]:+5.1f} [{d[1][1]:+.1f}, {d[1][2]:+.1f}]", flush=True)
        r = 1000 * K.launch_rms(R.pick(a.train, cond, "roll+mu")["numbers"], D, L.GEO, False, threads=2)[:, 1]; print(f"  wall friction curve (best rolling filter {np.nanmean(r):.1f} mm): " + ", ".join(f"{w}: {np.nanmean(err(dict(q, mu_w=w))):.1f}" for w in (.01, .05, .1, .15, .2, .25, .3, .4, .6, 1.)))


def perfect(a):
    """No filter: forecasts from the true state at the arrival time, launch-mean RMS (mm) at 0.5 s on the scored frames of the 'ideal' camera."""
    rec, raw, D, l, t, ta = load("ideal"); ok = D["ok"][:, 1] > 0; n = len(raw); P = np.zeros((len(l), 2)); W = np.zeros((len(l), 3)); v, _ = truth(raw, l, ta); move, p = K._core.slipkf_move, K._p; b_ahead, _ = ahead(raw, l, ta)
    for i, r in enumerate(raw): q = l == i; P[q] = np.stack([np.interp(ta[q], r["t_phys"], r["pos"][:, j]) for j in (0, 1)], 1); W[q] = RAD * np.stack([np.interp(ta[q], r["t_phys"], r["spin"][:, j]) for j in range(3)], 1)
    true = [dict(mu_s=float(r["phys_mu_s"]), mu_w=float(r["phys_mu_w"]), a0=float(r["phys_a0"]), k=float(r["phys_k"]), e_wall=float(r["phys_e_wall"]), e_arm=float(r["phys_e_arm"]), beta=0.0, c_t=1.0) for r in raw]; u = np.hypot(v[:, 0] - W[:, 1], v[:, 1] + W[:, 0]); slide = u > SLIDE

    def brake(S, x, T):
        ms = ctypes.c_double(0.001)
        for _ in range(500):
            if math.hypot(S[2] - S[5], S[3] + S[4]) > 0.0035 * 9.81 * x["mu_s"] and (w := math.hypot(S[4], S[5])) > 1e-9: S[4:6] *= 1 - min(1.0, 0.0035 * math.exp(S[7]) * (1 + x["k"] * math.hypot(S[2], S[3])) / w)
            move(p(S), ms, 1, p(T), p(L.GEO), 1)

    def err(slip, th, resist=False):
        """th: function launch -> numbers.  Error (mm) of every scored block.  resist: rolling resistance also brakes the spin while the ball slides, as in C (step 2, section 4);
        not in our filter.  Steps of 1 ms: brake the spin by 3.5 a_r, then the normal law."""
        T = [K._th(th(i)) for i in range(n)]; A = [th(i)["a0"] for i in range(n)]; e = np.full(len(l), np.nan)
        for q in np.flatnonzero(ok): i = l[q]; S = np.array([*P[q], *v[q], *W[q], math.log(A[i]), 0.0]); (brake(S, th(i), T[i]) if resist else move(p(S), ctypes.c_double(0.5), 50, p(T[i]), p(L.GEO), int(slip))); e[q] = 1000 * np.hypot(S[0] - D["tg"][q, 1, 0], S[1] - D["tg"][q, 1, 1])
        return e
    show = lambda name, e: print(f"  {name:66s} {np.nanmean(np.sqrt(by_launch(e ** 2, l, ok, n))):6.1f} mm   sliding now {e[ok & slide].mean():6.1f}   rolling, bounce ahead {e[ok & ~slide & (b_ahead > 0)].mean():6.1f}   rolling, free {e[ok & ~slide & (b_ahead == 0)].mean():5.1f}", flush=True)
    m = lambda s, f: (lambda i, q=R.pick(s, "ideal", f)["numbers"]: dict(q, a0=true[i]["a0"])); print("Simulator C, development-test launches, perfect state, no filter: launch-mean RMS at 0.5 s, and mean errors of single frames")
    show("rolling law, true constants", err(False, lambda i: true[i])); show("slip law, true constants", err(True, lambda i: true[i])); show("slip law + rolling resistance while sliding (as in C), true constants", err(True, lambda i: true[i], True)); show("rolling law, numbers learned on B (roll+mu), true deceleration", err(False, m("B", "roll+mu"))); show("slip law, numbers learned on B (slip+mu), true deceleration", err(True, m("B", "slip+mu"))); show("slip law, numbers learned on C (slip+mu), true deceleration", err(True, m("C", "slip+mu")))
    print(f"  slip law, true constants, floor friction multiplied by a factor (true median {np.median([x['mu_s'] for x in true]):.2f}): " + ", ".join(f"{f}: {np.nanmean(np.sqrt(by_launch(err(True, lambda i: dict(true[i], mu_s=f * true[i]['mu_s'])) ** 2, l, ok, n))):.1f}" for f in (.6, .7, .8, .9, 1., 1.1, 1.2)))
    print(f"  the same with one value for all launches: " + ", ".join(f"{f}: {np.nanmean(np.sqrt(by_launch(err(True, lambda i: dict(true[i], mu_s=f)) ** 2, l, ok, n))):.1f}" for f in (.15, .2, .25, .3, .35)))
    for s in "BC": q = R.pick(s, "ideal", "slip+mu")["numbers"]; print(f"  learned on {s}: " + ", ".join(f"{k} {q[k]:.2f}" for k in ("mu_s", "mu_w", "a0", "k", "e_wall", "e_arm", "beta")))
    print("  true medians on C: " + ", ".join(f"{k} {np.median([x[k] for x in true]):.2f}" for k in ("mu_s", "mu_w", "a0", "k", "e_wall", "e_arm")))


def restitution(a):
    print("Restitution of walls and arm base: learned constant -> true value of every launch (scaled to the same mean) / adapted by the filter (+E); 0.5 s error in mm, change with 95 % interval")
    for s, law in (("A", "roll"), ("B", "slip"), ("B", "roll"), ("C", "slip"), ("C", "roll")):
        for cond in a.conds.split(","):
            _, raw, D, *_ = load(cond, s=s); q, qE = (R.pick(s, cond, f"{law}+mu{x}")["numbers"] for x in ("", "+E")); e, ea = (np.array([float(r["e" if s == "A" else f"phys_{n}"]) for r in raw]) for n in ("e_wall", "e_arm")); rms = lambda p: 1000 * K.launch_rms(p, D, L.GEO, law == "slip")[:, 1]
            base = rms(q); true = np.array([rms(dict(q, e_wall=min(0.999, q["e_wall"] * x / e.mean()), e_arm=min(0.999, q["e_arm"] * y / ea.mean())))[j] for j, (x, y) in enumerate(zip(e, ea))]); f = lambda d: "{:+.1f} [{:+.1f}, {:+.1f}]".format(*boot(d))
            print(f"  {s} {cond:9s} {law}+mu: {np.nanmean(base):.1f}; true value {f(true - base)}; adapted {f(rms(qE) - base)}; spread of the true values {100 * e.std() / e.mean():.0f} %", flush=True)


if __name__ == "__main__": ap = argparse.ArgumentParser(); ap.add_argument("what"); ap.add_argument("--train", default="B"); ap.add_argument("--conds", default="ideal,all_real"); a = ap.parse_args(); dict(parts=parts, spin=spin, numbers=numbers, perfect=perfect, restitution=restitution)[a.what](a)
