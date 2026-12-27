"""Why is an arrival at a wall not a clean hit? Counts the first rule that fails, and shows where the balls turn (is the wall where the league says?)."""
import sys; sys.path.insert(0, "/home/haidar/.local/lib/python3.10/site-packages")
import numpy as np
z = np.load(sys.argv[1]); M, K = z["M"], list(z["keys"]); D = {k: M[:, i] for i, k in enumerate(K)}; key = D["match"] * 1000 + D["event"]; best = np.array([max(np.flatnonzero(key == e), key=lambda i: (D["clean"][i], D["seen_before"][i] + D["seen_after"][i])) for e in np.unique(key)]); D = {k: v[best] for k, v in D.items()}; n = len(best)
R = [("ball is not at the wall (more than 10 cm away from it)", np.abs(D["stop"]) >= 100), ("at a goal", D["goal"] == 1), ("not seen well before", ~(D["seen_before"] > .8)), ("not seen well after", ~(D["seen_after"] > .8)), ("robot within 20 cm", D["robot"] <= 200), ("flying", D["height"] >= 40), ("slower than 0.3 m/s", ~(D["vn"] > 300)), ("not rolling freely before", ~((D["a_before"] > -1000) & (D["a_before"] < 400)))]
left = np.ones(n, bool); print(f"{n} arrivals")
for t, bad in R: b = left & bad; left &= ~bad; print(f"   {b.sum():4d}  {t}")
print(f"   {left.sum():4d}  CLEAN, {(D['useful'] == 1).sum()} of them USEFUL (0.6 m/s or faster)")
for w, nme in enumerate(("x+", "x-", "y+", "y-")):
    s = (D["wall"] == w) & (np.abs(D["stop"]) < 100) & (D["seen_after"] > .5); print(f"   wall {nme}: {s.sum()} balls turn at", np.round(np.percentile(D["stop"][s], [10, 50, 90])).astype(int) if s.sum() > 2 else np.round(D["stop"][s]).astype(int), "mm from the expected place")
a = D["a_before"][(np.abs(D["stop"]) < 100) & np.isfinite(D["a_before"])]; print("   change of speed before the hit [m/s2], 10 / 25 / 50 / 75 / 90 %:", np.round(np.percentile(a, [10, 25, 50, 75, 90]) / 1000, 2))
