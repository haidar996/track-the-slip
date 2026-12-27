"""Can a reader rebuild the filter from the paper alone?  This filter was written from section 4 of paper/main.tex (equations 2 to 11) without looking at slipkf.py or slipkf_core.cpp.
It uses the learned constants of the appendix (full precision from the result files) and gets the real recordings of both events.  Its errors per hit are compared with the stored results of the locked tests.
This is a reproduction with fixed constants: nothing is learned or chosen, no new test.
Without options: section 4 as it stands since this review.  Three details were missing in the text before (found with this program); each can be taken out again:
  start=plain   the error of the first spin is not correlated with the error of the first velocity
  v0=0          the variance of the first velocity comes from the two detections only (without the additional 0.05 m/s)
  impact=exact  the ball bounces at the exact moment within the step (ours: on a straight line back to the wall and away from it)
Usage: python3 -W ignore -B from_the_paper.py [year=2025|2026] [law=rolling] [start=plain] [v0=0] [impact=exact]"""
import sys, json; sys.dont_write_bytecode = True
from pathlib import Path
R = Path(__file__).resolve().parents[2]; OPT = dict(a.split("=") for a in sys.argv[1:]); sys.argv = sys.argv[:1]; sys.path[:0] = [str(R / "experiments/real_ball"), str(R)]
import numpy as np, glob
import real_data as RD, real_test as T                                    # only for reading the recordings and the list of scored times
ROLL = OPT.get("law") == "rolling"; G, L = 9.81, 6.0; X, Y, VX, VY, WX, WY, WZ, ELL, DEL = range(9)


def impact(s, face, th):
    """Equations 7 to 10.  face: outward unit vector (n, 3)."""
    v, w = np.c_[s[:, VX:VY + 1], np.zeros(len(s))], s[:, WX:WZ + 1]; vn = (v * face).sum(1, keepdims=True); e = np.clip(th["e_wall"] + s[:, [DEL]] - th["beta"] * vn, 0.05, 0.99)
    if ROLL: s = s.copy(); s[:, VX:VY + 1] = (-e * vn * face + th["c_t"] * (v - vn * face))[:, :2]; return s                                                    # 4.8: no spin, one constant for the speed along the wall
    c = v + np.cross(w, face); uw = c - (c * face).sum(1, keepdims=True) * face; size = np.linalg.norm(uw, axis=1, keepdims=True)
    J = -np.minimum(2 / 7, th["mu_w"] * (1 + e) * vn / np.maximum(size, 1e-12)) * uw; v2 = v - (1 + e) * vn * face; w2 = w + 2.5 * np.cross(face, J); s = s.copy(); s[:, VX:VY + 1] = v2[:, :2] + J[:, :2]; s[:, WX:WZ + 1] = w2; return s


def move(s, dt, th):
    """The motion between two images.  As section 4.4 says since this review, the ball first moves the whole step without walls; behind a wall it goes back on a straight line, bounces, and moves on with the new velocity on a straight line.  impact=exact: the first reading of the old text, the bounce at the exact moment."""
    if OPT.get("impact") == "exact": return exact(s, dt, th)
    s, hit = exact(s, dt, th, walls=False)[0], np.zeros(len(s), bool)
    for ax in (0, 1):
        sg = np.where(s[:, ax] >= 0, 1.0, -1.0); j = np.flatnonzero((s[:, ax] * sg > L) & (s[:, 2 + ax] * sg > 0))
        if len(j): f = np.zeros((len(j), 3)); f[:, ax] = sg[j]; b = ((s[j, ax] * sg[j] - L) / (s[j, 2 + ax] * sg[j]))[:, None]; s[j, :2] -= s[j, 2:4] * b; s[j] = impact(s[j], f, th); s[j, :2] += s[j, 2:4] * b; hit[j] = True
    return s, hit


def exact(s, dt, th, walls=True):
    """Equations 3 to 6 and the walls.  s: (n, 9), dt: (n,).  Returns the new states and whether a wall was hit."""
    s, rem, hit = s.copy(), np.broadcast_to(dt, len(s)).astype(float).copy(), np.zeros(len(s), bool)
    a_step = np.exp(s[:, ELL]) * (1 + th["k"] * np.hypot(s[:, VX], s[:, VY]))
    for _ in range(12):
        go = rem > 1e-12
        if not go.any(): break
        u = np.c_[s[:, VX] - s[:, WY], s[:, VY] + s[:, WX]]; m = np.hypot(*u.T); slide = (m > 1e-9) & (not ROLL); v = s[:, VX:VY + 1]; sp = np.hypot(*v.T)
        mu = 1.0 if ROLL else th["mu_s"]; A = np.where(slide[:, None], mu * G * u / np.maximum(m, 1e-12)[:, None], a_step[:, None] * v / np.maximum(sp, 1e-12)[:, None])                      # deceleration vector
        end = np.where(slide, 2 * m / (7 * mu * G), sp / a_step); t = np.minimum(rem, end); wall = np.full(len(s), -1)
        for i, (ax, sg) in enumerate(((0, 1), (0, -1), (1, 1), (1, -1)) if walls else ()):                                                                                             # first time at a wall: sg (p + v t - A t^2 / 2) = L
            d, b, c = L - sg * s[:, ax], sg * v[:, ax], sg * A[:, ax]; disc = b * b - 2 * c * d
            with np.errstate(all="ignore"): q = np.where(disc >= 0, 2 * d / (b + np.sqrt(np.maximum(disc, 0))), np.inf)
            ok = (b > 0) & (disc >= 0) & (q < t) & (q >= 0) | (b > 0) & (d <= 0); t = np.where(ok, np.maximum(np.where(d <= 0, 0, q), 0), t); wall = np.where(ok, i, wall)
        t = np.where(go, t, 0.0); s[:, :2] += v * t[:, None] - 0.5 * A * t[:, None] ** 2; v2 = v - A * t[:, None]; done = go & slide & (wall < 0) & (t >= end - 1e-15); h = A / (mu * G)
        w = np.where(slide[:, None], s[:, WX:WY + 1] + 2.5 * mu * G * t[:, None] * np.c_[-h[:, 1], h[:, 0]], np.c_[-v2[:, 1], v2[:, 0]]); w = np.where(done[:, None], np.c_[-v2[:, 1], v2[:, 0]], w)
        rest = ~slide & (t >= end) & go; v2 = np.where(rest[:, None], 0, v2); s[:, VX:VY + 1] = v2; s[:, WX:WY + 1] = 0 if ROLL else np.where(rest[:, None], 0, w); rem = np.where(rest & (wall < 0), 0, rem - t)
        a_step = np.where(slide, np.exp(s[:, ELL]) * (1 + th["k"] * np.hypot(*v2.T)), a_step)
        for i, f in enumerate(((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0))):
            j = go & (wall == i)
            if j.any(): s[j] = impact(s[j], np.tile(np.array(f, float), (j.sum(), 1)), th); hit |= j
        a_step = np.where(go & (wall >= 0), np.exp(s[:, ELL]) * (1 + th["k"] * np.hypot(s[:, VX], s[:, VY])), a_step)
    return s, hit


def step(s, P, dt, th):
    """Equation 11: state and covariance over one image interval.  The derivative by central differences."""
    n, e = len(s), 1e-6; new, hit = move(s, dt, th); D = np.repeat(s[:, None], 18, 1); k = np.arange(9); D[:, k, k] += e; D[:, 9 + k, k] -= e; F = move(D.reshape(-1, 9), np.repeat(dt, 18), th)[0].reshape(n, 18, 9)
    A = np.swapaxes((F[:, :9] - F[:, 9:]) / (2 * e), 1, 2); Q = np.zeros((n, 9, 9)); v2 = s[:, VX] ** 2 + s[:, VY] ** 2
    for i in (0, 1): Q[:, i, i] = th["q"] * dt ** 3 / 3; Q[:, i, i + 2] = Q[:, i + 2, i] = th["q"] * dt ** 2 / 2; Q[:, i + 2, i + 2] = th["q"] * dt + hit * th["sig_b"] ** 2 * v2; Q[:, i + 4, i + 4] = th.get("q_w", 0) * dt + hit * th.get("sig_w", 0) ** 2 * v2
    Q[:, WZ, WZ] = hit * th.get("sig_w", 0) ** 2 * v2; Q[:, ELL, ELL] = th["q_mu"] * dt; return new, A @ P @ np.swapaxes(A, 1, 2) + Q


def update(s, P, z, th):
    S = P[:, :2, :2] + th["sigma"] ** 2 * np.eye(2); K = np.swapaxes(np.linalg.solve(S, P[:, :2]), 1, 2); s = s + (K @ (z - s[:, :2])[:, :, None])[:, :, 0]
    if OPT.get("limits"): s[:, ELL] = np.clip(s[:, ELL], -4, 1.5)
    return s, (lambda M: (M + np.swapaxes(M, 1, 2)) / 2)(P - K @ P[:, :2])


def start(z1, z2, dt, th):
    if ROLL: th = dict(th, s_m=1.0, s0=0.0, q_w=0.0, sig_w=0.0)
    v = (z2 - z1) / dt[:, None]; n = len(z1); s = np.zeros((n, 9)); s[:, :2], s[:, 2:4] = z2, v; s[:, WX], s[:, WY] = -(1 - th["s_m"]) * v[:, 1], (1 - th["s_m"]) * v[:, 0]; s[:, ELL] = np.log(th["a0"]); P = np.zeros((n, 9, 9)); r = th["sigma"] ** 2
    for i in (0, 1): P[:, i, i] = r; P[:, i, i + 2] = P[:, i + 2, i] = r / dt; P[:, i + 2, i + 2] = 2 * r / dt ** 2 + (0 if "v0" in OPT else 0.05 ** 2)
    sw = th["s0"] * np.hypot(*v.T) + 0.02
    if OPT.get("start") != "plain":                                                                                                                           # the first spin follows from the first velocity, so their errors belong together
        C = np.zeros((9, 9)); C[:4, :4] = np.eye(4); C[WX, VY], C[WY, VX] = -(1 - th["s_m"]), 1 - th["s_m"]; P = C @ P @ C.T
    P[:, WX, WX] += sw ** 2; P[:, WY, WY] += sw ** 2; P[:, WZ, WZ] = 0.05 ** 2; P[:, ELL, ELL] = th["s_l"] ** 2; return s, P


def errors(H, th, tau=0.5):
    """Mean over the scored times of the squared distance, root, one number per hit, in mm (equation 12)."""
    N = max(len(h["t"]) for h in H); n = len(H); on = np.zeros(n, bool); s, P = np.zeros((n, 9)), np.zeros((n, 9, 9)); sq, cnt = np.zeros(n), np.zeros(n); q = [np.flatnonzero(h["use"]) for h in H]
    for k in range(N):
        live = np.array([k < len(h["t"]) for h in H]); go = np.flatnonzero(on & live)
        if len(go):
            dt = np.array([H[i]["t"][k] - H[i]["t"][k - 1] for i in go]); s[go], P[go] = step(s[go], P[go], dt, th); z = np.array([H[i]["Z"][k] for i in go]); seen = np.array([H[i]["use"][k] for i in go]); old = np.array([H[i]["Z"][q[i][q[i] < k][-1]] for i in go]); seen &= ~(z == old).all(1)
            j = go[seen]; s[j], P[j] = update(s[j], P[j], z[seen], th)
        b = np.array([i for i in range(n) if q[i][1] == k])
        if len(b): z1, z2 = (np.array([H[i]["Z"][q[i][m]] for i in b]) for m in (0, 1)); dt = np.array([H[i]["t"][q[i][1]] - H[i]["t"][q[i][0]] for i in b]); s[b], P[b] = start(z1, z2, dt, th); on[b] = True
        if k % 6: continue
        I, G_ = [], []
        for i in np.flatnonzero(on & live):
            h, t = H[i], H[i]["t"][k]; m = np.abs(h["td"] - t) <= 0.05
            if t - h["t"][q[i][0]] < 0.1 - 1e-9 or m.sum() < 3 or np.hypot(*np.polyfit(h["td"][m], h["xd"][m], 1)[0]) < 0.05: continue
            p, good = RD.target(h, np.array([t + tau]))
            if good[0]: I.append(i); G_.append(p[0])
        if I:
            f = s[I].copy()
            for _ in range(round(tau / 0.01)): f = move(f, np.full(len(I), 0.01), th)[0]                                    # 4.7: steps of 10 ms without noise
            sq[I] += ((f[:, :2] - np.array(G_)) ** 2).sum(1); cnt[I] += 1
    return 1000 * np.sqrt(sq / np.where(cnt, cnt, np.nan))


class names:
    def __init__(s, keep): s.keep = keep
    def glob(s, p): return [str(Path(p).parent / f"{k}.npz") for k in sorted(s.keep) if (Path(p).parent / f"{k}.npz").exists()]


if __name__ == "__main__":
    Y5 = R / "outputs/real_ball_2025"; J = json.loads((Y5 / "result.json").read_text()); N5, N6, E5 = ("roll", "roll+mu", "E|rolling") if ROLL else ("none", "slip+mu", "E|ours"); th5 = min((json.loads((Y5 / f"learned/{N5}_s{j}.json").read_text()) for j in range(3)), key=lambda r: r["train_mm"])["numbers"]; th6 = json.loads(Path(T.LOCKED).read_text())[N6]["numbers"]
    for y in OPT.get("year", "2026,2025").split(","):
        if y == "2026": RD.OFFSET, RD.glob = 12.0, glob; H, th, old = RD.load_hits(T.NEW), th6, np.load(T.NEW / "result.npz", allow_pickle=True)["E|" + N6][:, 1]
        else: RD.OFFSET, RD.glob = J["offset_mm"], names(J["test_matches"]); z = np.load(Y5 / "result.npz", allow_pickle=True); H, th, old = RD.load_hits(Y5), th5, z[E5][z["kind"] == 0][:, 1]
        e = errors(H, {**dict(beta=0.0), **th}); d = np.abs(e - old); print(f"{y}: {len(H)} hits, paper filter {np.nanmean(e):.2f} mm, stored {np.nanmean(old):.2f} mm; difference per hit: median {np.nanmedian(d):.3f}, largest {np.nanmax(d):.2f} mm; the same hits without a number: {(np.isnan(e) == np.isnan(old)).all()}", flush=True)
