"""Smallest example: a ball rolls to a wall and back.  The filter sees positions only.  Run: python3 example.py"""
import json
from pathlib import Path
import numpy as np
from slipkf import SlipKF

numbers = json.loads((Path(__file__).parent / "outputs/step3/B_ideal/slip+mu_s0.json").read_text())["numbers"]   # learned in simulation
wall, v, dt = 1.22, 1.5, 1 / 60                     # place of the wall (m), speed (m/s), time between two images (s)
hit, e, mu = 0.5, 0.70, 0.22                        # moment of the hit (s), restitution, sliding friction
back = (5 / 7 * e - 4 / 49) * v; slide = (e * v - back) / (mu * 9.81)      # equation (1) of the paper


def truth(t):
    if t <= hit: return wall - v * (hit - t)
    s = t - hit; a = min(s, slide)
    return wall - (e * v * a - mu * 9.81 * a * a / 2 + back * max(0.0, s - slide))


est = SlipKF(numbers, slip=True)
for k in range(37):                                 # images until 0.1 s after the hit
    est.update(k * dt, (truth(k * dt), 0.8))
x, y, vx, vy = est.forecast(0.5)
print(f"position now {truth(est.t):.3f} m; forecast 0.5 s ahead {x:.3f} m, true {truth(est.t + 0.5):.3f} m; speed forecast {vx:.2f} m/s")
