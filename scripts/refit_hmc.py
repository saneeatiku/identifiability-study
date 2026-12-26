"""Re-run NUTS with longer chains on data sets that failed convergence checks.

Flag (clear failure): R-hat > 1.05 or bulk ESS < 100.
Longer run: 4 chains x (1500 warm-up + 2000 draws), target acceptance 0.98.
The first-pass diagnostics are kept in *_first fields.  Resumable.
"""
import argparse, glob, os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import numpy as np, jax, jax.numpy as jnp
from idstudy.models import SCENARIOS, simulate
from idstudy.inference import make_laplace, make_hmc, hmc_dataset
from run import RAW, seeds


def flagged(d):
    return (d["rhat"].max(1) > 1.05) | (d["ess"].min(1) < 100)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--budget", type=float, default=1e9)
    ap.add_argument("--scenarios", nargs="+", default=None)
    a = ap.parse_args()
    start = time.time()
    for path in sorted(glob.glob(f"{RAW}/*__hmc.npz")):
        name, n, w, _ = os.path.basename(path).split("__")
        if a.scenarios and name not in a.scenarios:
            continue
        d = dict(np.load(path))
        if "refit" not in d:
            d["refit"] = np.zeros(len(d["ndiv"]), bool)
            for k in ("rhat", "ess", "ndiv"):
                d[k + "_first"] = d[k].copy()
        todo = np.where(flagged(d) & ~d["refit"])[0]
        if not len(todo):
            continue
        i_noise, i_win = int(n[1]), int(w[1])
        sc = SCENARIOS[name]
        z, logy, T, sig = simulate(sc, i_noise, i_win, 100)
        lap = make_laplace(sc, T, sig)
        nuts = make_hmc(sc, T, sig, num_warmup=1500, num_samples=2000,
                        num_chains=4, target_accept=0.98, max_depth=9)
        done = 0
        for i in todo:
            if time.time() - start > a.budget:
                break
            seed = seeds(name, i_noise, i_win, int(i), "refit")
            rng = np.random.default_rng(seed)
            starts = np.vstack([np.zeros(sc.dim), rng.standard_normal((5, sc.dim))])
            zm, cov = map(np.asarray, lap(jnp.array(logy[i]), jnp.array(starts)))
            flat, diag = hmc_dataset(nuts, logy[i], zm, cov, seed % (2 ** 31))
            lo, hi = np.quantile(flat, [0.025, 0.975], axis=0)
            for k, v in dict(mean=flat.mean(0), sd=flat.std(0), lo=lo, hi=hi,
                             u=(flat < z[i]).mean(0), **diag).items():
                d[k][i] = v
            d["refit"][i] = True
            done += 1
        np.savez_compressed(path + ".tmp.npz", **d)
        os.replace(path + ".tmp.npz", path)
        print(name, n, w, "refit", done, "of", len(todo), flush=True)
        jax.clear_caches()
        if time.time() - start > a.budget:
            sys.exit(3)


if __name__ == "__main__":
    main()
