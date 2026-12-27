"""Uncertainty of the bounce only where the uncertain restitution can cause it (idea: Payne, Kong, Johnson 2022, 'uncertainty aware salted Kalman filter'), set by hand, nothing learned.
s_E = uncertainty of the restitution at a bounce (state 8 of the filter, its derivative is in the motion).  The equal noise in all directions (sig_b for the velocity, sig_w for the spin) is made smaller at the same time.  Numbers of hop+bank, belief frozen."""
import sys; A = sys.argv[1:]; sys.argv = sys.argv[:1]
import hand as HA, numpy as np
from real_learn import interval
n, s, m = HA.normal, HA.sl, HA.m; base = HA.err(tb=100.); roll = HA.err("roll+hop"); fast = n & (HA.v >= 1.5); X = lambda k: (lambda z: k * z)
print("sig_b, sig_w of hop+bank:", np.round([[HA.N["hop+bank", i][k] for k in ("sig_b", "sig_w", "beta", "e_wall")] for i in HA.FO], 3).tolist()); print(f"{'':44s} 90 normal  36 fast  19 sliding   normal against frozen"); row = lambda t, e: print(f"{t:44s}{e[n].mean():9.1f}{e[fast].mean():9.1f}{e[s].mean():11.1f}     " + "{:+.2f} [{:+.2f}, {:+.2f}]".format((e - base)[n].mean(), *interval((e - base)[n], m[n])), flush=True)
row("rolling + hop", roll); row("frozen (now)", base)
for t, c in (("s_E 0.03", dict(s_E=.03)), ("s_E 0.07", dict(s_E=.07)), ("s_E 0.12", dict(s_E=.12)), ("s_E 0.07, sig_b / 3", dict(s_E=.07, sig_b=X(1 / 3))), ("s_E 0.07, sig_w / 2", dict(s_E=.07, sig_w=X(.5))), ("s_E 0.07, sig_w / 5", dict(s_E=.07, sig_w=X(.2))), ("s_E 0.07, sig_b / 3, sig_w / 5", dict(s_E=.07, sig_b=X(1 / 3), sig_w=X(.2))), ("sig_w / 2", dict(sig_w=X(.5))), ("sig_w / 5", dict(sig_w=X(.2))), ("sig_b x 3", dict(sig_b=X(3))), ("sig_b / 3", dict(sig_b=X(1 / 3)))): row(t, HA.err(tb=100., q_E=1e-8, **c))
