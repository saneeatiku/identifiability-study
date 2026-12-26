"""Ablations: PINN physics weight, PINN ensemble, prior width, coverage at a fixed truth."""
import argparse, os, sys, time, zlib
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from dataclasses import replace
import numpy as np, jax, jax.numpy as jnp
from idstudy.models import SCENARIOS, NOISE, simulate, solve
from idstudy.inference import make_laplace, make_hmc, hmc_dataset, make_profile, profile_dataset
from idstudy.pinn import make_pinn
from run import RAW, gaussian_summary

OUT = os.path.join(os.path.dirname(RAW), "extras")


def save(name, **kw):
    np.savez_compressed(f"{OUT}/{name}.npz", **kw)
    print(name, flush=True)


def lap_fit(lap, sc, y, seed):
    starts = np.vstack([np.zeros(sc.dim), np.random.default_rng(seed).standard_normal((5, sc.dim))])
    return tuple(map(np.asarray, lap(jnp.array(y), jnp.array(starts))))


def physics_weight(name, w, sr):
    sc = SCENARIOS[name]
    z, logy, T, sig = simulate(sc, 1, w, 100)
    run, init = make_pinn(sc, T, sig, sr)
    rows = []
    for i in range(20):
        p, v, it, _ = run(jnp.array(logy[i]), init(i))
        r = gaussian_summary(np.asarray(p), np.sqrt(np.clip(np.asarray(v), 1e-12, None)), z[i])
        r["iters"] = int(it)
        rows.append(r)
    return {k: np.array([r[k] for r in rows]) for k in rows[0]} | {"ztrue": z[:20]}


def ensemble(name, w):
    sc = SCENARIOS[name]
    z, logy, T, sig = simulate(sc, 1, w, 100)
    run, init = make_pinn(sc, T, sig, 0.1)
    means = np.array([[np.asarray(run(jnp.array(logy[i]), init(1000 * m + i))[0])
                       for m in range(5)] for i in range(20)])
    mu, sd = means.mean(1), means.std(1, ddof=1)
    return dict(mean=mu, sd=sd, lo=mu - 1.96 * sd, hi=mu + 1.96 * sd, ztrue=z[:20])


def prior_width(name, factor):
    base = SCENARIOS[name]
    sc = replace(base, tau=tuple(factor * t for t in base.tau))
    T, sig = sc.windows[2], NOISE[0]
    # one fixed data set, generated at the prior centre, for both prior widths
    y = np.log(np.asarray(solve(base, jnp.zeros(base.dim), T)))
    y = y + sig * np.random.default_rng(7).standard_normal(y.shape)
    lap, nuts = make_laplace(sc, T, sig), make_hmc(sc, T, sig, 1000, 2000, 4, 0.95, 9)
    zm, cov = lap_fit(lap, sc, y, 1)
    flat, diag = hmc_dataset(nuts, y, zm, cov, 11)
    return dict(sd_natural=flat.std(0) * np.array(sc.tau), rhat=diag["rhat"])


TRUTH = {"lv_full": {1: 2.0}, "lv_prey": {1: 2.0, 4: -2.0}, "sir_sus": {0: 2.0, 4: -2.0}}


def fixed_truth(name, method, n=100):
    sc = SCENARIOS[name]
    zt = np.zeros(sc.dim)
    for k, v in TRUTH[name].items():
        zt[k] = v
    T, sig = sc.windows[2], NOISE[1]
    f = np.log(np.asarray(solve(sc, jnp.array(zt), T)))
    rng = np.random.default_rng(zlib.crc32(name.encode()))
    lap = make_laplace(sc, T, sig)
    nuts = make_hmc(sc, T, sig) if method == "hmc" else None
    pl = make_profile(sc, T, sig) if method == "pl" else None
    rows = []
    for i in range(n):
        y = f + sig * rng.standard_normal(f.shape)
        if method == "pl":
            r = profile_dataset(sc, pl, y, zt, np.random.default_rng(i))
            rows.append(dict(u=r["u"]))
            continue
        zm, cov = lap_fit(lap, sc, y, i)
        if method == "lap":
            rows.append(dict(u=gaussian_summary(zm, np.sqrt(np.diag(cov)), zt)["u"]))
        else:
            flat, d = hmc_dataset(nuts, y, zm, cov, i)
            rows.append(dict(u=(flat < zt).mean(0), rhat=d["rhat"]))
    return {k: np.array([r[k] for r in rows]) for k in rows[0]} | {"ztrue": zt}


def tasks():
    for name in TRUTH:
        for m in ("lap", "pl", "hmc"):
            yield f"fixed__{name}__{m}", lambda name=name, m=m: fixed_truth(name, m)
    for name in ("lv_full", "lv_prey", "sir_sus"):
        for fac in (1, 2):
            yield f"prior__{name}__x{fac}", lambda name=name, fac=fac: prior_width(name, fac)
    for name in ("sir_rep", "lv_prey"):
        for w in range(3):
            for sr in (1.0, 0.01):
                yield f"physw__{name}__w{w}__{sr}", lambda name=name, w=w, sr=sr: physics_weight(name, w, sr)
    for name in ("sir2", "sir_rep"):
        yield f"ens__{name}", lambda name=name: ensemble(name, 1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--budget", type=float, default=1e9)
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    start = time.time()
    for name, fn in tasks():
        if os.path.exists(f"{OUT}/{name}.npz"):
            continue
        if time.time() - start > 0.6 * a.budget:
            sys.exit(3)
        save(name, **fn())
        jax.clear_caches()
