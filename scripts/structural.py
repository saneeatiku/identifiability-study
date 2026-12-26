"""Numerical rank of the noise-free sensitivity matrix d log y / d z."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import numpy as np, pandas as pd, jax, jax.numpy as jnp
from idstudy.models import SCENARIOS, solve


def singular_ratios(sc, n_draws=20, seed=0):
    """Smallest/largest singular value at random parameter values (long window)."""
    J = jax.jit(jax.jacfwd(lambda z: jnp.log(solve(sc, z, sc.windows[2])).ravel()))
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n_draws):
        s = np.linalg.svd(np.asarray(J(jnp.array(0.5 * rng.standard_normal(sc.dim)))), compute_uv=False)
        out.append(s[-1] / s[0])
    return np.array(out)


if __name__ == "__main__":
    rows = [dict(scenario=n, params=sc.dim, median_ratio=np.median(r), max_ratio=r.max())
            for n, sc in SCENARIOS.items() for r in [singular_ratios(sc)]]
    df = pd.DataFrame(rows)
    df.to_csv("results/structural.csv", index=False)
    print(df.to_string(index=False))
