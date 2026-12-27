"""Learn the additions of the extended filter (docs/plan_limits_2026-12-25.md, part 2).  Only OLD data; the 242 test hits and the final launches are never read.
Same learning program as in the main test (step_10b_learn.learn: 200 steps, 3 starts, the start with the smallest learning error counts).
A variant is a list of additions joined with '+': lam, kap, hop, grip, bank, freeze (the belief in the three starts is frozen at the first bounce), fast, bend (see slipkf_core.cpp in this folder); 'none' = our filter, 'roll' = the rolling filter, 'roll+bend' = the rolling filter with the new bounce.
  learn.py real DATA VARIANTS [PART/PARTS]     DATA = normal (the 90 old hits) or both (90 + the 30 hits that were left out because the ball did not roll freely)
                                               or free (90 + those of the 30 that nobody pushed: clean.py, smooth path before the wall and no touch after it); leave one match out
  learn.py sim SET CONDS VARIANTS [PART/PARTS] SET = A or B; tested on the 75 development-test launches of the same simulator and, for B, on 150 development launches of C
Finished files are skipped.  Results: outputs/limits/xkf/"""
import sys, os, json, time; sys.dont_write_bytecode = True
from pathlib import Path
HERE = Path(__file__).resolve().parent; R = HERE.parents[2]; A = sys.argv[1:]; sys.argv = sys.argv[:1]; os.environ["XKF"] = "lam,kap,hop,grip,bank,bend,blank,forget,mid,back,fast,freeze"; sys.path[:0] = [str(HERE), str(R / "experiments/real_ball"), str(R / "experiments"), str(R)]
import numpy as np
import slipkf as K; assert "xkf" in K.__file__
import step_10b_learn as S10, step_11f_residual as RS
OUT, SLIDE, HS = R / "outputs/limits/xkf", R / "outputs/limits/slide_old", (0.2, 0.5, 1.0)
GROUP = dict(lam="lam", kap="kap", hop="hop", ef="hop", grip="grip", cn="bank", b0="bank", b1="bank", vb="bend", pb="bend", tb="blank", fg="forget", sh2="mid", sh3="back", bv="fast", fz="freeze"); SIM_GEO = S10.GEO


def switch(variant):
    """Switch the additions on or off; returns the name of the locked filter that they belong to."""
    on = set(variant.split("+")) - {"none", "roll"}; assert on <= set(GROUP.values()), on
    for n, g in GROUP.items(): K.SPEC[n] = (*K.SPEC[n][:4], ("all" if g in ("bend", "hop") else "slip") if g in on else "off")
    K.SPEC["beta"] = (*K.SPEC["beta"][:4], "off" if "bend" in on else "all"); on_roll = variant.split("+")[0] == "roll"
    K.SPEC["s_m"] = (*K.SPEC["s_m"][:4], "off" if "bank" in on else "slip"); return "roll+mu" if on_roll else "slip+mu"


def data(kind):
    """The hits, and whether a hit is one of the 90 normal ones."""
    from real_data import load_hits
    H = load_hits(); n = len(H); X = load_hits(SLIDE) if kind != "normal" else []
    if kind == "free": C = np.load(OUT / "clean.npz"); assert len(C["free"]) == n + len(X); X = [x for x, f, k in zip(X, C["free"][n:], C["kink_after"][n:]) if f and not k > 15]
    return H + X, np.arange(n + len(X)) < n


def cams(H):
    """Camera place (x, y, height above the ball; m) for every hit, in the coordinates of this hit (same formulas as real_data.load_hits)."""
    import real_data as RD, ast; out = {}
    for folder in (RD.FOLDER, SLIDE):
        for f in sorted((folder / "fits").glob("2026-*.npz")):
            F, raw = np.load(f), np.load(folder / f.name); c = {k: i for i, k in enumerate(F["keys"])}; M = F["M"]; info = json.loads(str(raw["info"])); W = RD.walls_of(info); rb = info["ball_radius"] or 21.5; CAM = ast.literal_eval(info["camera_xyz_and_pixels"])
            if len(M) == 0: continue
            U = M[M[:, c["useful"]] == 1]
            for e in np.unique(U[:, c["event"]]):
                v = U[U[:, c["event"]] == e]; seen = np.round(v[:, c["seen_before"]] + v[:, c["seen_after"]], 3); q = v[np.lexsort((v[:, c["cam"]], -seen))[0]]; ax, sg, _, wall = W[int(q[c["wall"]])]; side = (W[2][3] if ax == 0 else W[0][3]) - rb - RD.OFFSET; lh = q[c["along"]]; C = CAM[int(q[c["cam"]])]
                out[f.name[8:-4], int(e)] = (RD.L - (wall - rb - RD.OFFSET - sg * C[ax]) / 1000, RD.L * np.sign(lh) + (C[1 - ax] - np.sign(lh) * side) / 1000, (C[2] - rb) / 1000)
    return np.array([out[h["match"], h["event"]] for h in H], float)


def folds(H): m = np.array([h["match"] for h in H]); return {str(i): np.flatnonzero(m == x) for i, x in enumerate(sorted(set(m)))}, m


def real(kind, variants, part, parts):
    from real_data import build, GEO
    H, _ = data(kind); S10.GEO = GEO; D, D3 = build(H, (0.5,))[0], build(H, HS)[0]; D["cam"] = D3["cam"] = cams(H); FO, _ = folds(H); t0 = time.time()
    for v, i, j in [(v, i, j) for v in variants for i in FO for j in range(3)][part::parts]:
        p = OUT / f"real_{kind}" / f"{v}_fold{i}_s{j}.json"
        if p.exists(): continue
        f = switch(v); tr = np.setdiff1d(np.arange(len(H)), FO[i]); S10.BATCH = len(tr); t = time.time(); x, on, r = S10.learn(D, tr, tr, f, j, 200, 0.08, 1); th = K.to_params(x, on); p.parent.mkdir(parents=True, exist_ok=True)
        e = 1000 * K.launch_rms(th, D3, GEO, f.startswith("slip"), ids=FO[i], threads=1); p.write_text(json.dumps(dict(variant=v, fold=i, start=j, test=FO[i].tolist(), train_mm=1000 * r["train_error"], at_bound=r["at_bound"], skipped=r["skipped_steps"], numbers={k: float(th[k]) for k, o in zip(K.NAMES, on) if o}, error_mm=e.tolist(), seconds=time.time() - t)))
        print(f"{kind} {v} fold {i} start {j}: learning error {1000 * r['train_error']:.1f}, left-out match {np.nanmean(e[:, 1]):.1f} mm, at a limit {r['at_bound']}, {time.time() - t:.0f} s (total {time.time() - t0:.0f} s)", flush=True)


def sim(s, conds, variants, part, parts):
    t0 = time.time(); have = None
    for c, v, j in [(c, v, j) for c in conds for v in variants for j in range(3)][part::parts]:
        p = OUT / f"sim_{s}_{c}" / f"{v}_s{j}.json"
        if p.exists(): continue
        if have != c: D, D3, tr, va, te = S10.load(s, c, 350); DC = K.make_data(RS.records("C", c, S10.SPLIT["val"] + S10.SPLIT["test"]), HS, S10.prepare) if s == "B" else None; have = c
        f = switch(v); slip = f.startswith("slip"); t = time.time(); x, on, r = S10.learn(D, tr, va, f, j, 200, 0.08, 1); th = K.to_params(x, on); p.parent.mkdir(parents=True, exist_ok=True); e = 1000 * K.launch_rms(th, D3, SIM_GEO, slip, ids=te, threads=1); q = 1000 * K.launch_rms(th, DC, SIM_GEO, slip, threads=1) if s == "B" else np.zeros((0, 3))
        p.write_text(json.dumps(dict(variant=v, set=s, cond=c, start=j, train_mm=1000 * r["train_error"], at_bound=r["at_bound"], skipped=r["skipped_steps"], numbers={k: float(th[k]) for k, o in zip(K.NAMES, on) if o}, error_mm=e.tolist(), error_C_mm=q.tolist(), seconds=time.time() - t)))
        print(f"{s} {c} {v} start {j}: learning error {1000 * r['train_error']:.1f}, own test {np.nanmean(e[:, 1]):.1f}" + (f", C {np.nanmean(q[:, 1]):.1f}" if len(q) else "") + f" mm, at a limit {r['at_bound']}, {time.time() - t:.0f} s (total {time.time() - t0:.0f} s)", flush=True)


if __name__ == "__main__":
    pt = tuple(int(x) for x in A[-1].split("/")) if "/" in A[-1] else (0, 1)
    if A[0] == "real": real(A[1], A[2].split(","), *pt)
    else: sim(A[1], A[2].split(","), A[3].split(","), *pt)
