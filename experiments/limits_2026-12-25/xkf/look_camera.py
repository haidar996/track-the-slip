"""How much does the camera view of a ball IN THE AIR cost?  (limit 7)   Old hits only.
After the wall a ball hops: vertical speed 0.32 of its speed towards the wall (measured, docs/real_ball_check_2026-12-25.md, section 7), later hops with half of it (EF).  The camera hangs about 6 m high, so a ball at the height h looks shifted away from the camera by (x - camera) h / (camera height - h).
Test: this shift is computed from the speed towards the wall and removed from the pictures (what a filter that knows the camera could do); then the same filters with the same numbers, no new learning."""
import sys; sys.dont_write_bytecode = True
from pathlib import Path
sys.argv = sys.argv[:1]; sys.path.insert(0, str(Path(__file__).resolve().parent))
import look_errors as LO, numpy as np
import real_data as RD
K, LE, H, normal, a, m = LO.K, LO.LE, LO.H, LO.normal, LO.a, LO.m; HOP, EF, G = .32, .5, 9.81
def height(t, vz):
    h, s = np.zeros_like(t), 0.0
    for _ in range(4):
        T = 2 * vz / G
        if T < .012: break
        q = (t >= s) & (t < s + T); u = t[q] - s; h[q] = vz * u - G * u ** 2 / 2; s += T; vz *= EF
    return h
def flat(h, cam, share, truth=None):
    """The hit with the camera shift removed (share 1), or untouched (0); truth = the same for the later positions that the forecast is compared with (default: the same share)."""
    f = lambda t, x, s: x + (np.array(cam[:2]) - x) * (s * height(t, HOP * h["speed_in"]) / cam[2])[:, None]; return h | dict(xd=f(h["td"], h["xd"], share if truth is None else truth), Z=np.where(h["use"][:, None], f(h["t"], h["Z"], share), h["Z"]))
if __name__ == "__main__":
    CAM = LE.cams(H); T = np.load(LE.OUT / "turn.npz"); C = np.load(LE.OUT / "clean.npz"); ok = C["free"] & ~(C["kink_after"] > 15); up = []
    for i, h in enumerate(H): h["speed_in"] = abs(h["speed"]); cam = CAM[i]; up.append((np.hypot(RD.L - cam[0], h["xd"][np.argmin(np.abs(h["td"])), 1] - cam[1]) / cam[2], (RD.L - cam[0]) / cam[2]))
    up = np.array(up); sp = np.array([h["speed_in"] for h in H]); print(f"distance of the hit from the camera / camera height: median {np.median(up[:, 0]):.2f} ({up[:, 0].min():.2f} to {up[:, 0].max():.2f}); largest height of the first hop: median {100 * np.median((HOP * sp) ** 2 / 2 / G):.1f} cm, fastest {100 * ((HOP * sp) ** 2 / 2 / G).max():.1f} cm; shift at the top: median {1000 * np.median((HOP * sp) ** 2 / 2 / G * up[:, 0]):.0f} mm, largest {1000 * ((HOP * sp) ** 2 / 2 / G * up[:, 0]).max():.0f} mm")
    groups = (("90 normal", normal), ("normal, slower than 1.5 m/s", normal & (sp < 1.5)), ("normal, faster", normal & (sp >= 1.5)), ("still slide, free", ~normal & (a <= -1) & ok)); E = {}
    for name, share, truth in (("as the camera sees it", 0., 0.), ("shift removed", 1., 1.), ("removed only for filter", 1., 0.), ("removed only for truth", 0., 1.), ("shift added (control)", -1., -1.)):
        Q = [flat(h, CAM[i], share, truth) for i, h in enumerate(H)]; D = RD.build(Q, LE.HS)[0]
        for f in ("slip+mu", "roll+mu"):
            e = np.full(len(H), np.nan)
            for u in sorted(set(m)): q = np.flatnonzero(m == u); e[q] = 1000 * K.launch_rms(LO.best(LE.R / f"outputs/real_ball/learned_v2/{f}_fold{LO.match.get(u, 'all')}_s?.json"), D, RD.GEO, f == "slip+mu", ids=q, threads=1)[:, 1]
            E[name, f] = e; print(f"{name:24s} {f:8s} " + "   ".join(f"{g} {np.nanmean(e[s]):6.1f}" for g, s in groups))
