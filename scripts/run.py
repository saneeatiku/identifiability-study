"""Resumable experiment runner.  Each call works for --budget seconds, then exits.

    python scripts/run.py --methods lap pl vi hmc --scenarios dev
    python scripts/run.py --methods pinn --scenarios dev
Exit code 3 means "work remains: call again".
"""
import argparse
import os
import sys
import time
import zlib

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import numpy as np
import jax
import jax.numpy as jnp
from jax.scipy.stats import norm

from idstudy.models import SCENARIOS, DEV, simulate
from idstudy.inference import (make_laplace, make_profile, profile_dataset, make_vi,
                               make_hmc, hmc_dataset)
from idstudy.pinn import make_pinn

RAW = os.path.join(os.path.dirname(__file__), "..", "results", "raw")
N_SIM = 100
N_USE = dict(lap=100, pl=100, vi=100, hmc=100, pinn=40)


def seeds(*key):
    return zlib.crc32("|".join(map(str, key)).encode())


def gaussian_summary(mean, sd, ztrue):
    return dict(mean=mean, sd=sd, u=np.asarray(norm.cdf((ztrue - mean) / sd)),
                lo=mean - 1.959964 * sd, hi=mean + 1.959964 * sd)


def run_cell(sc, i_noise, i_win, method, z, logy, T, sig, sigma_r=0.1, n=None):
    n = n or N_USE[method]
    rows = []
    lap = make_laplace(sc, T, sig)
    if method == "pl":
        fns = make_profile(sc, T, sig)
    elif method == "vi":
        vis = {"vif": make_vi(sc, T, sig, True), "vim": make_vi(sc, T, sig, False)}
    elif method == "hmc":
        nuts = make_hmc(sc, T, sig)
    elif method == "pinn":
        pinn, init = make_pinn(sc, T, sig, sigma_r)
    for i in range(n):
        seed = seeds(sc.name, i_noise, i_win, i)
        rng = np.random.default_rng(seed)
        y, zt = jnp.array(logy[i]), z[i]
        t0 = time.time()
        if method in ("lap", "vi", "hmc"):
            starts = np.vstack([np.zeros(sc.dim), rng.standard_normal((5, sc.dim))])
            zm, cov = map(np.asarray, lap(y, jnp.array(starts)))
            sd = np.sqrt(np.clip(np.diag(cov), 1e-12, None))
        if method == "lap":
            row = gaussian_summary(zm, sd, zt)
        elif method == "pl":
            row = profile_dataset(sc, fns, logy[i], zt, rng)
        elif method == "vi":
            row = {}
            for tag, vi in vis.items():
                m, V = vi(y, jnp.array(zm), jax.random.PRNGKey(seed))
                s = gaussian_summary(np.asarray(m), np.sqrt(np.diag(np.asarray(V))), zt)
                row.update({f"{tag}_{k}": v for k, v in s.items()})
        elif method == "hmc":
            flat, diag = hmc_dataset(nuts, logy[i], zm, cov, seed % (2 ** 31))
            lo, hi = np.quantile(flat, [0.025, 0.975], axis=0)
            row = dict(mean=flat.mean(0), sd=flat.std(0), lo=lo, hi=hi,
                       u=(flat < zt).mean(0), **diag)
        elif method == "pinn":
            p, v, it, prms = pinn(y, init(seed))
            row = gaussian_summary(np.asarray(p), np.sqrt(np.clip(np.asarray(v), 1e-12, None)), zt)
            row.update(iters=int(it), phys_rms=float(prms))
        row["sec"] = time.time() - t0
        rows.append(row)
    out = {k: np.array([r[k] for r in rows]) for k in rows[0]}
    out["ztrue"] = z[:n]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--methods", nargs="+", default=list(N_USE))
    ap.add_argument("--scenarios", nargs="+", default=["dev"])
    ap.add_argument("--budget", type=float, default=1e9)
    a = ap.parse_args()
    names = list(DEV) if a.scenarios == ["dev"] else a.scenarios
    os.makedirs(RAW, exist_ok=True)
    start, longest = time.time(), 0.0
    for method in a.methods:
        for name in names:
            for i_noise in range(3):
                for i_win in range(3):
                    path = f"{RAW}/{name}__n{i_noise}__w{i_win}__{method}.npz"
                    if os.path.exists(path):
                        continue
                    if time.time() - start + 1.15 * longest > a.budget:
                        sys.exit(3)
                    t = time.time()
                    sc = SCENARIOS[name]
                    z, logy, T, sig = simulate(sc, i_noise, i_win, N_SIM)
                    out = run_cell(sc, i_noise, i_win, method, z, logy, T, sig)
                    np.savez_compressed(path + ".tmp.npz", **out)
                    os.replace(path + ".tmp.npz", path)
                    longest = max(longest, time.time() - t)
                    print(f"{method} {name} n{i_noise} w{i_win}: {time.time()-t:.1f}s", flush=True)
                    jax.clear_caches()


if __name__ == "__main__":
    main()
