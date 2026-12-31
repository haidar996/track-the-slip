"""Do the weight FILES give the errors of the paper?  Loads the 96 files of the networks for real balls (outputs/corrected_networks/real_tested and real_corrected), forecasts the known test hits, and compares with the stored errors of every hit.
Nothing is learned; no test.  (The files of the simulation need no such check: networks.py eval reads them.)  Needs the wall hits that the programs read from the match logs.
Run from ball_estimation/:  python3 -W ignore -B experiments/corrected_catching_2026-12-31/weights.py          (two processes, about a minute)"""
import json, subprocess, sys, time; from pathlib import Path; ARG = sys.argv[1:]; sys.path.insert(0, str(Path(__file__).resolve().parent))
import networks as W; import numpy as np, torch


def one(year, base, program):
    """All files of one event, one filter and one set of programs."""
    f = W.R / "experiments/real_ball_2025/net_fair.py"; s = f.read_text(); s = s[:s.index('if __name__ == "__main__":')]
    for a, b in (('OUT = NEW / "net_fair"; OUT.mkdir(exist_ok=True); VAL = {}', "OUT = _OUT; VAL = {}; _CORE(K)"),): assert s.count(a) == 1; s = s.replace(a, b)
    where = W.OUT / f"real_{program}"; sys.argv = [str(f), year] + ["slip"] * (base == "slip"); G = {"__name__": "net_fair", "__file__": str(f), "_OUT": where, "_CORE": W.correct if program == "corrected" else lambda M: None}; exec(compile(s, str(f), "exec"), G)
    old, seen = G["data"], {}          # the readings of the filter are the same for all networks on it
    def data(H, num, slip): k = (id(H), json.dumps(num, sort_keys=True), slip); seen.setdefault(k, None); seen[k] = old(H, num, slip) if seen[k] is None else seen[k]; return seen[k]
    G["data"] = data; H = G["H5"] if year == "2025" else G["N"]; own = {("roll", "2025"): lambda: G["r5"], ("roll", "2026"): lambda: G["r6"], ("slip", "2025"): lambda: G["fit"](G["best"]("learned", "none")), ("slip", "2026"): lambda: G["Q"]["slip+mu"]["numbers"]}[base, year](); far = {}
    for tag in (("own",) if base == "slip" else ()) + ("pooled", "tuned", "other") + ((("40" if year == "2025" else "90"),) if base == "roll" else ()):
        name = f"{year}_{tag}{'_slip' if base == 'slip' else ''}"; C = [torch.load(where / f"{name}_s{k}.pt", weights_only=False) for k in range(3)]; e = np.array([G["test"](H, c) if "numbers" in c else G["score"](H, own, c) for c in C])          # own files
        folder = where if program == "corrected" else W.Y5 / ("net" if tag in ("40", "90") else "net_fair"); z = np.load(folder / f"{name}.npy"); e = e.mean(0) if z.ndim == 2 else e; assert e.shape == z.shape and (np.isnan(e) == np.isnan(z)).all(), name; far[name] = float(np.nanmax(np.abs(e - z)))
    print(f"{program:9s} {year} {base}: {3 * len(far)} files, {len(H)} hits, largest difference to the stored errors (mm):", {k: f"{v:.0e}" for k, v in far.items()}, "PASSED" if max(far.values()) < 1e-3 else "FAILED", flush=True)


if ARG: one(*ARG)
else:
    t = time.time(); jobs = [(y, b, p) for p in ("tested", "corrected") for y in ("2026", "2025") for b in ("roll", "slip")]; print(time.strftime("%Y-%m-%d %H:%M:%S"), "files of the networks for real balls", flush=True); good = True
    for pair in zip(jobs[::2], jobs[1::2]):
        P = [subprocess.Popen([sys.executable, "-W", "ignore", "-B", __file__, *j], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True) for j in pair]
        for p in P: out, err = p.communicate(); print(out.strip() or err[-900:], flush=True); good &= p.returncode == 0 and "PASSED" in out
    print("ALL FILES PASSED" if good else "NOT PASSED", f"{time.time() - t:.0f} s"); sys.exit(not good)
