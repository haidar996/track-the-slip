"""AFTER the evaluations, an analysis and no test.  Corrects net25.py large.
The error there (found in the review of 2026-12-27): the network took its steps on 332 hits of 2026, but the rolling filter below it had the constants of 2025; the 40 hits of 2025 only chose the epoch.
So it learned to correct a filter that does not fit the floor of its learning hits.  That is unfair to the network.
Here every hit gets the rolling filter of its own event, and hits of the event of the test are learned, too.  Rules, written before the first run:
  net_fair.py 2025    test: the 281 hits of 2025.   Much data: 332 hits of 2026 (90 + 242).   Own data: the 40 learning hits of 2025.
  net_fair.py 2026    test: the 242 hits of 2026.   Much data: 321 hits of 2025 (40 + 281).   Own data: the 90 learning hits of 2026.
  pooled   one learning run on the much data and about three quarters of the own data; the other own matches choose the epoch
  tuned    first the much data (a quarter of its matches chooses the epoch), then the own data with a tenth of the step size (split as in net25.py small)
  other    the first half of "tuned" alone: a network that has never seen the event of the test
Three seeds each, network, inputs, loss and number of steps as in net25.py.  ALL variants are reported; the paper compares with the best one (chosen on the test hits, in the network's favour).

  net_fair.py 2025|2026 slip     added on 2026-12-27 after the results above were known, rules written before the first run: the same network on the SLIP filter of the event.
Question: does the known law still help when the network has much data?  Also "own": only the own data, as net25.py small did it for the rolling filter.
Comparison: network on the slip filter against network on the rolling filter and against the slip filter alone, 0.5 s ahead.  With much data the variant (pooled or tuned) is, for both filters, the one with the smaller
mean validation error (for the rolling filter: tuned for 2025, pooled for 2026).  Reported whatever comes out."""
import sys, math, time, json; sys.dont_write_bytecode = True; EV, SL = sys.argv[1], sys.argv[2:] == ["slip"]; sys.argv = sys.argv[:1] + ["none"]
from pathlib import Path
HERE = Path(__file__).resolve().parent; code = (HERE / "net25.py").read_text().replace("< 1e-5, w", "< 5e-5, w");          # check of the traced filter: mean difference below 0.05 mm instead of 0.01 mm; one hit of 2026 with an irregular clock (0.97 mm) is too much for the mean of a small group
__file__ = str(HERE / "net25.py"); exec(compile(code[:code.index('if A[0] == "small"')], __file__, "exec"))          # data, filters and helpers of net25.py, without its runs
OUT = NEW / "net_fair"; OUT.mkdir(exist_ok=True); VAL = {}


def tensors(parts, m=None, sd=None):
    """parts: (hits, constants of the rolling filter).  Every part keeps its own filter."""
    P = [data(H, num, SL) for H, num in parts if len(H)]
    if m is None: m, sd = S.normal(np.concatenate([X for _, X, _ in P])); sd = np.where(sd < 1e-9, 1.0, sd)
    t = [(S.pad((X - m) / sd, D), S.pad(D["tg"].reshape(-1, 3, 2) - F, D), S.pad(D["ok"].reshape(-1, 3).astype(np.float32), D)) for D, X, F in P]; w = max(int(D["nb"].max()) for D, _, _ in P); return [torch.cat(x)[:, :w] for x in zip(*t)], m, sd          # w: after the last reading there is only padding, which counts in no error


def run(tr, va, seed, tag, start=None, lr=6e-3):
    """The learning loop of net25.train; start = a learned network that goes on."""
    (XT, RT, OT), m, sd = tensors(tr, *(() if start is None else (start["mean"], start["sd"]))); (Xq, Rq, Oq), *_ = tensors(va, m, sd)
    if start is None: e0, has = S.rms((RT ** 2).sum(-1), OT); scale = np.array([float(e0[:, j][has[:, j]].mean()) for j in range(3)])
    else: scale = start["scale"]
    torch.manual_seed(seed); g = np.random.default_rng([seed, 11]); net = S.Net(scale); start and net.load_state_dict(start["net"]); sc = torch.tensor(scale, dtype=torch.float32); mean = torch.tensor(m / sd, dtype=torch.float32)
    def val():
        with torch.no_grad(): e, h = S.rms(((net(Xq) - Rq) ** 2).sum(-1), Oq); return 1000 * float(e[:, 1][h[:, 1]].mean())
    first = val(); best = (first, 0, {k: v.clone() for k, v in net.state_dict().items()}); opt = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=1e-4); n = len(XT); parts = math.ceil(n / 32); epochs = math.ceil(880 / parts)
    for ep in range(1, epochs + 1):
        for z in opt.param_groups: z["lr"] = lr * (0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * (ep - 1) / epochs)))
        for i in np.array_split(g.permutation(n), parts):
            i = torch.from_numpy(i); one = torch.ones(len(i), 1, 1); sy = torch.from_numpy(g.choice([-1.0, 1.0], (len(i), 1, 1)).astype(np.float32)); X1, R1 = S.turn(XT[i] + mean, RT[i], one, sy, 0 * one); X1 = X1 - mean
            e, h = S.rms(((net(X1) - R1) ** 2).sum(-1), OT[i]); loss = sum(e[:, j][h[:, j]].mean() / sc[j] for j in range(3)) / 3; opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step()
        v = val()
        if v < best[0] - 1e-3: best = (v, ep, {k: x.clone() for k, x in net.state_dict().items()})
    print(f"   {tag} seed {seed}: {n} hits, {len(Xq)} for the epoch; validation {first:.1f} -> {best[0]:.1f} mm, epoch {best[1]} of {epochs}", flush=True); VAL.setdefault(tag, []).append(best[0]); return dict(net=best[2], mean=m, sd=sd, scale=scale)


def score(H, num, c): return test(H, c | dict(numbers=num, slip=SL))


if __name__ == "__main__":
    t0 = time.time(); far, own, H, nf, no, ours, roll = (O + N, L5, H5, r6, r5, z5["E|ours"][u], z5["E|rolling"][u]) if EV == "2025" else (L5 + H5, O, N, r5, r6, z6["E|slip+mu"], z6["E|roll+mu"])
    if SL:
        s5, s6 = fit(best("learned", "none")), Q["slip+mu"]["numbers"]; nf, no = (s6, s5) if EV == "2025" else (s5, s6); D, _, F = data(H, no, True); e = np.array([np.sqrt((((F - D["tg"].reshape(-1, 3, 2)) ** 2).sum(-1) * D["ok"].reshape(-1, 3))[o // 6:o // 6 + b].sum(0) / np.maximum(c, 1)) for o, b, c in zip(D["off"], D["nb"], D["count"])]); print("check: the filter below the network is the tested slip filter, mean error 0.5 s ahead", round(1000 * float(e[:, 1][D["count"][:, 1] > 0].mean()), 1), "mm", flush=True)
    cut = lambda A, w, b: [h for h, x in zip(A, w) if x == b]; E = {k: [] for k in (("own",) if SL else ()) + ("pooled", "tuned", "other")}
    for s in range(3):
        w, q = quarter(own, s), quarter(far, s); a, b = cut(own, w, False), cut(own, w, True)
        if SL: E["own"].append(score(H, no, run([(a, no)], [(b, no)], s, "own")))
        E["pooled"].append(score(H, no, run([(far, nf), (a, no)], [(b, no)], s, "pooled")))
        c = run([(cut(far, q, False), nf)], [(cut(far, q, True), nf)], s, "other"); E["other"].append(score(H, no, c)); E["tuned"].append(score(H, no, run([(a, no)], [(b, no)], s, "tuned", c, 6e-4)))
    m = np.array([h["match"] for h in H]); print(f"\n{EV}: {len(H)} test hits; rolling {np.nanmean(roll, 0).round(1)}, slip filter {np.nanmean(ours, 0).round(1)} mm at 0.2 / 0.5 / 1.0 s")
    for k, x in E.items():
        e = np.mean(x, 0); r, r1 = T.compare(ours[:, 1], e[:, 1], m), T.compare(ours[:, 2], e[:, 2], m); np.save(OUT / f"{EV}_{k}{'_slip' if SL else ''}.npy", np.array(x))
        print(f"   network, {k:6s} {np.nanmean(e, 0).round(1)}, seeds at 0.5 s {[round(float(np.nanmean(y[:, 1])), 1) for y in x]}; slip filter minus network at 0.5 s {r['difference']:+.1f} [{r['low']:+.1f}, {r['high']:+.1f}], better in {r['matches_better']} of {r['matches']} matches; at 1.0 s {r1['difference']:+.1f} [{r1['low']:+.1f}, {r1['high']:+.1f}]")
    print("mean validation error (mm):", {k: round(float(np.mean(v)), 1) for k, v in VAL.items() if k != "other"})
    if SL:
        pick = min(("pooled", "tuned"), key=lambda k: np.mean(VAL[k])); base = {"2025": "tuned", "2026": "pooled"}[EV]; few = np.load(NEW / "net" / {"2025": "2025_40.npy", "2026": "2026_90.npy"}[EV]); much = np.load(OUT / f"{EV}_{base}.npy").mean(0); print(f"network on the slip filter against network on the rolling filter (much data: {pick} against {base})")
        for t, a, b in (("few hits", np.mean(E["own"], 0), few), ("much data", np.mean(E[pick], 0), much)):
            for j, w in enumerate(("0.2", "0.5", "1.0")): r = T.compare(a[:, j], b[:, j], m); print(f"   {t}, {w} s: {r['b']:.1f} -> {r['a']:.1f} mm, {r['difference']:+.1f} [{r['low']:+.1f}, {r['high']:+.1f}], better in {r['matches_better']} of {r['matches']} matches")
    print(f"{time.time() - t0:.0f} s")
