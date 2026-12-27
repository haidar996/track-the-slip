"""Which hits have large errors, and why?  Also: how does the ball move BEFORE the wall (fits of the measured positions, no filter)?  Run: python3 -W ignore -B look_errors.py"""
import numpy as np
from real_data import load_hits, FOLDER
H = load_hits(); z = np.load(FOLDER / "learned_v2" / "result.npz"); R, S, PR, PS = z["E|roll+mu"], z["E|slip+mu"], z["P|roll+mu"], z["P|slip+mu"]; u = sorted(set(z["match"])); q = lambda x: np.round(np.nanpercentile(x, [10, 25, 50, 75, 90, 100]), 1)
print("0.5 s, percentiles 10/25/50/75/90/100 over the hits:   roll+mu", q(R[:, 1]), "  slip+mu", q(S[:, 1])); print("   hit comes later:  roll+mu", q(PR[:, 0]), "  slip+mu", q(PS[:, 0])); print("   after the hit:    roll+mu", q(PR[:, 2]), "  slip+mu", q(PS[:, 2]))


def before(h):
    """Deceleration along the path in windows of 0.2 s before the wall (m/s^2) and speeds."""
    t, x = h["td"], h["xd"]; m = t < -0.02; out = []
    for a in (-1.0, -0.8, -0.6, -0.4, -0.2):
        w = m & (t >= a) & (t < a + 0.2)
        if w.sum() < 10: out += [(np.nan, np.nan)]; continue
        c = np.polyfit(t[w] - a - 0.1, x[w], 2); v = c[1]; sp = np.hypot(*v); out.append((sp, -2 * (c[0] @ v) / sp))
    return np.array(out)


B = np.array([before(h) for h in H]); print("\nbefore the wall, windows of 0.2 s from -1.0 to 0 s: median speed", np.round(np.nanmedian(B[:, :, 0], 0), 2), "m/s, median braking", np.round(np.nanmedian(B[:, :, 1], 0), 2), " 90 %:", np.round(np.nanpercentile(B[:, :, 1], 90, axis=0), 2), "m/s^2; hits per window", np.isfinite(B[:, :, 0]).sum(0))
print("\nworst 14 hits (hit, match, speed at the wall, start | speeds in the windows | braking in the windows | roll+mu, slip+mu | hit later | after)")
for i in np.argsort(-np.nanmax(np.c_[R[:, 1], S[:, 1]], 1))[:14]: print(f"  {i:2d}  m{u.index(z['match'][i])}  {H[i]['speed']:.2f}  {H[i]['t'][0]:+.2f} |", np.round(B[i, :, 0], 2), "|", np.round(B[i, :, 1], 1), f"| {R[i, 1]:.0f} {S[i, 1]:.0f} | {PR[i, 0]:.0f} {PS[i, 0]:.0f} | {PR[i, 2]:.0f} {PS[i, 2]:.0f}")
d = S[:, 1] - R[:, 1]; print("\nlargest differences slip+mu minus roll+mu:", [(int(i), f"m{u.index(z['match'][i])}", round(float(d[i]))) for i in np.r_[np.argsort(d)[:6], np.argsort(-d)[:6]]])
