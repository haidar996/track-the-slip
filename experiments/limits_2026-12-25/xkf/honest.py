"""Is the choice 'belief frozen' only fitted to the match with 11 of the 19 sliding balls?  The remedy is chosen again for every match, WITHOUT looking at that match (hand-set versions, numbers of hop+bank learned on the other matches), and then used on it.
Rule of the choice: smallest mean error on the sliding balls of the other matches, but the normal hits of the other matches may lose at most 1 mm."""
import hand as HA, numpy as np
from real_learn import interval
V = {"as learned": {}, "tb 0.1": dict(tb=.1), "tb 0.3": dict(tb=.3), "tb 1": dict(tb=1.), "frozen": dict(tb=100.), "fg 1": dict(fg=1.), "fg 3": dict(fg=3.), "fg 10": dict(fg=10.), "cn x 3": dict(cn=lambda z: 3 * z), "cn x 10": dict(cn=lambda z: 10 * z), "backspin 1.2": dict(sh3=1.2), "q_w / 3": dict(q_w=lambda z: z / 3), "s0 0.3": dict(s0=.3)}
E = {k: HA.err(**c) for k, c in V.items()}; n, s, m = HA.normal, HA.sl, HA.m; base, roll = E["as learned"], HA.err("roll+hop"); pick = np.full(len(m), np.nan); print("match left out                                    sliding   chosen without it     sliding balls of this match: as learned -> chosen (rolling + hop)")
for u in sorted(set(m)):
    o = m != u; ok = {k: e[o & s].mean() for k, e in E.items() if e[o & n].mean() <= base[o & n].mean() + 1}; b = min(ok, key=ok.get); q = m == u; pick[q] = E[b][q]
    print(f"{u[17:62]:48s}{(q & s).sum():6d}     {b:16s}" + (f"     {base[q & s].mean():6.1f} -> {pick[q & s].mean():6.1f}  ({roll[q & s].mean():.1f})" if (q & s).any() else ""))
for t, g in (("19 sliding balls", s), ("90 normal hits", n)):
    for w, r in (("as learned", base), ("rolling + hop", roll)): d = pick[g] - r[g]; lo, hi = interval(d, m[g]); print(f"{t}, chosen without the match, {pick[g].mean():.1f} mm, against {w} {r[g].mean():.1f}: {d.mean():+.1f} [{lo:+.1f}, {hi:+.1f}], better in {(d < 0).sum()} of {g.sum()}")
print("\nFrozen belief, numbers of hop+bank as learned: sliding balls match by match (mm): as learned -> frozen (rolling + hop), balls better than the rolling filter")
for u in sorted(set(m[s])): q = (m == u) & s; print(f"{u[17:62]:48s}{q.sum():3d}   {base[q].mean():6.1f} -> {E['frozen'][q].mean():6.1f}  ({roll[q].mean():.1f})   {(E['frozen'][q] < roll[q]).sum()} of {q.sum()}")
q = s & ~np.array(["ITAndroids" in u for u in m]); print(f"without the match with 11 balls: {q.sum()} balls, as learned {base[q].mean():.1f}, frozen {E['frozen'][q].mean():.1f}, rolling + hop {roll[q].mean():.1f}")
