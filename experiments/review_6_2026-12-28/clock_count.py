"""Review 6: facts about the real recordings that the paper states: hits at a regular image rate (there real_data.py replaces the time stamps by the regular clock of the camera), images per second, noise of the positions,
number of learning matches and hits.  Only counts, no filter runs.  Noise: standard deviation per axis from second differences of the raw positions in the last 0.25 s before the hit (a rolling ball moves almost on a straight line there).
Run from ball_estimation/:  python3 -W ignore -B experiments/review_6_2026-12-28/clock_count.py"""
import sys, json; sys.dont_write_bytecode = True
from pathlib import Path
R = Path(__file__).resolve().parents[2]; sys.argv = sys.argv[:1]; sys.path[:0] = [str(R / "experiments/real_ball"), str(R / "experiments"), str(R)]
import numpy as np, real_data as RD, real_test as T
J = json.loads((R / "outputs/real_ball_2025/result.json").read_text()); ALL = RD.glob


class names:
    def __init__(s, keep): s.keep = keep
    def glob(s, p): return [str(Path(p).parent / f"{k}.npz") for k in sorted(s.keep) if (Path(p).parent / f"{k}.npz").exists()]


def facts(name, H):
    rate = [(h["t"][-1] - h["t"][0]) / (len(h["t"]) - 1) for h in H if h["regular"]]; s = []
    for h in H:
        k = (h["td"] > -0.25) & (h["td"] < -0.01); x = 1000 * h["xd"][k]
        if k.sum() >= 8: s.append(np.sqrt(np.mean(np.diff(x, 2, axis=0) ** 2) / 6))
    print(f"{name}: {sum(bool(h['regular']) for h in H)} of {len(H)} hits at a regular rate; {len({h['match'] for h in H})} matches; {1 / np.median(rate):.1f} images per second; noise {np.median(s):.2f} mm (median), 90 % below {np.percentile(s, 90):.2f} mm")


RD.OFFSET = 12.0; facts("2026", RD.load_hits(T.NEW)); facts("2026 learning", RD.load_hits(T.OLD)); print("2026: files of the learning folder:", len(list(T.OLD.glob("2026-*.npz"))))
RD.OFFSET, RD.glob = J["offset_mm"], names(J["test_matches"]); facts("2025", RD.load_hits(R / "outputs/real_ball_2025")); RD.glob = names(J["learning_matches"]); facts("2025 learning", RD.load_hits(R / "outputs/real_ball_2025"))
