"""RK4 accuracy against a 40-substep reference on the actual evaluation draws."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import numpy as np, pandas as pd, jax, jax.numpy as jnp
from idstudy import models as M

used = M.SUBSTEPS
rows = []
for name, sc in M.SCENARIOS.items():
    for w in range(3):
        Z = jnp.array(np.vstack([M.simulate(sc, i, w, 100)[0] for i in range(3)]))
        out = {}
        for S in (used, 40):
            M.SUBSTEPS = S
            out[S] = np.asarray(jax.jit(jax.vmap(lambda z: M.solve(sc, z, sc.windows[w])))(Z))
        M.SUBSTEPS = used
        e = np.abs(np.log(out[used]) - np.log(out[40])).max(axis=(1, 2))
        rows.append(dict(scenario=name, window=w, substeps=used, median=np.median(e),
                         q99=np.quantile(e, .99), max=e.max(), frac_over_0p01=(e > .01).mean()))
df = pd.DataFrame(rows)
os.makedirs("results", exist_ok=True)
df.to_csv("results/solver_accuracy.csv", index=False)
print(df.to_string(index=False))
