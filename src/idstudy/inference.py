"""Profile likelihood, Laplace, variational inference and NUTS on the exact ODE."""
from functools import partial

import numpy as np
import jax
import jax.numpy as jnp
from jax.scipy.stats import norm
from numpyro.infer.hmc import hmc
from numpyro.diagnostics import split_gelman_rubin, effective_sample_size

from .models import solve

CHI2_95 = 3.841458820694124


def residuals(sc, z, logy, T, sig):
    return ((logy - jnp.log(solve(sc, z, T))) / sig).ravel()


def lm(fun, z0, free, n_iter=40):
    """Levenberg-Marquardt for 0.5*||fun(z)||^2; coordinates with free=0 stay fixed."""
    def body(carry, _):
        z, lam, cost = carry
        r = fun(z)
        J = jax.jacfwd(fun)(z) * free
        H = J.T @ J
        A = H + lam * (jnp.diag(jnp.diag(H)) + jnp.eye(z.size))
        step = -jnp.linalg.solve(A, J.T @ r)
        cand = jnp.clip(z + step * free, -8.0, 8.0)
        rc = fun(cand)
        c_new = 0.5 * rc @ rc
        ok = jnp.isfinite(c_new) & (c_new < cost)
        return (jnp.where(ok, cand, z),
                jnp.clip(jnp.where(ok, lam / 3, lam * 4), 1e-9, 1e9),
                jnp.where(ok, c_new, cost)), None

    r0 = fun(z0)
    (z, _, cost), _ = jax.lax.scan(body, (z0, 1e-2, 0.5 * r0 @ r0), None, length=n_iter)
    return z, cost


# ---------------------------------------------------------------- profile likelihood
GRID = np.linspace(-4.0, 4.0, 33)


def make_profile(sc, T, sig):
    d = sc.dim

    def like(logy):
        return lambda z: residuals(sc, z, logy, T, sig)

    @jax.jit
    def fit(logy, starts):
        zs, cs = jax.vmap(lambda s: lm(like(logy), s, jnp.ones(d), 60))(starts)
        k = jnp.nanargmin(cs)
        return zs[k], cs[k]

    def constrained(logy, zhat, j, value):
        free = 1.0 - jax.nn.one_hot(j, d)
        best = jnp.inf
        for base in (zhat, jnp.zeros(d)):
            z0 = base.at[j].set(value)
            _, c = lm(like(logy), z0, free, 40)
            best = jnp.fmin(best, c)
        return best

    @jax.jit
    def at_truth(logy, zhat, ztrue):
        return jnp.array([constrained(logy, zhat, j, ztrue[j]) for j in range(d)])

    @jax.jit
    def curve(logy, zhat, j):
        # warm-started continuation outwards from the MLE, in both directions
        free = 1.0 - jax.nn.one_hot(j, d)

        def sweep(values, mask):
            def body(z, inp):
                v, m = inp
                z1, c1 = lm(like(logy), z.at[j].set(v), free, 12)
                return jnp.where(m, z1, z), jnp.where(m, c1, jnp.inf)
            return jax.lax.scan(body, zhat, (values, mask))[1]

        g = jnp.array(GRID)
        up = sweep(g, g >= zhat[j])
        down = sweep(g[::-1], (g < zhat[j])[::-1])[::-1]
        return jnp.fmin(up, down)

    return fit, at_truth, curve


def profile_dataset(sc, fns, logy, ztrue, rng):
    fit, at_truth, curve = fns
    d = sc.dim
    starts = jnp.array(np.vstack([np.zeros(d), rng.standard_normal((7, d))]))
    zhat, cmin = fit(jnp.array(logy), starts)
    cons = np.asarray(at_truth(jnp.array(logy), zhat, jnp.array(ztrue)))
    zhat, cmin = np.asarray(zhat), float(cmin)
    raw = 2 * (cons - cmin)
    delta = np.maximum(2 * (cons - min(cmin, np.nanmin(cons))), 0.0)
    u = np.asarray(norm.cdf(np.sign(ztrue - zhat) * np.sqrt(delta)))
    width, open_ = np.zeros(d), np.zeros(d, bool)
    for j in range(d):
        c = np.asarray(curve(jnp.array(logy), jnp.array(zhat), j))
        ref = min(cmin, np.nanmin(c))
        inside = GRID[2 * (c - ref) <= CHI2_95]
        lo = min(inside.min(initial=zhat[j]), zhat[j])
        hi = max(inside.max(initial=zhat[j]), zhat[j])
        width[j] = hi - lo
        # "open": the interval extends past +/-3 prior sd on at least one side
        open_[j] = (lo <= -3.0) or (hi >= 3.0)
    return dict(u=u, mean=zhat, width=width, open=open_,
                optfail=np.asarray(raw < -0.5))


# ---------------------------------------------------------------- MAP + Laplace
def make_laplace(sc, T, sig):
    d = sc.dim

    @jax.jit
    def run(logy, starts):
        fun = lambda z: jnp.concatenate([residuals(sc, z, logy, T, sig), z])
        zs, cs = jax.vmap(lambda s: lm(fun, s, jnp.ones(d), 60))(starts)
        z = zs[jnp.nanargmin(cs)]
        J = jax.jacfwd(fun)(z)
        return z, jnp.linalg.inv(J.T @ J)

    return run


# ---------------------------------------------------------------- variational
def make_vi(sc, T, sig, full_rank, n_steps=2000, n_mc=8, lr=0.02):
    d = sc.dim
    tril = jnp.tril(jnp.ones((d, d)), -1) if full_rank else jnp.zeros((d, d))

    def chol(p):
        return p["L"] * tril + jnp.diag(jnp.exp(p["ld"]))

    def neg_elbo(p, eps, logy):
        L = chol(p)
        zs = p["m"] + eps @ L.T
        r = jax.vmap(lambda z: residuals(sc, z, logy, T, sig))(zs)
        logjoint = -0.5 * jnp.sum(r ** 2, axis=1) - 0.5 * jnp.sum(zs ** 2, axis=1)
        return -(jnp.mean(logjoint) + jnp.sum(p["ld"]))

    @jax.jit
    def run(logy, z0, key):
        p = dict(m=z0, ld=jnp.full(d, jnp.log(0.1)), L=jnp.zeros((d, d)))
        zero = jax.tree.map(jnp.zeros_like, p)

        def body(carry, i):
            p, m, v, key = carry
            key, sk = jax.random.split(key)
            half = jax.random.normal(sk, (n_mc // 2, d))
            g = jax.grad(neg_elbo)(p, jnp.vstack([half, -half]), logy)
            gn = jnp.sqrt(sum(jnp.sum(x ** 2) for x in jax.tree.leaves(g)))
            g = jax.tree.map(lambda x: jnp.nan_to_num(x * jnp.minimum(1.0, 100.0 / (gn + 1e-12))), g)
            m = jax.tree.map(lambda a, b: 0.9 * a + 0.1 * b, m, g)
            v = jax.tree.map(lambda a, b: 0.99 * a + 0.01 * b * b, v, g)
            rate = lr * (0.05 + 0.95 * 0.5 * (1 + jnp.cos(jnp.pi * i / n_steps)))
            t = i + 1
            p = jax.tree.map(lambda x, a, b: x - rate * (a / (1 - 0.9 ** t)) /
                             (jnp.sqrt(b / (1 - 0.99 ** t)) + 1e-8), p, m, v)
            return (p, m, v, key), None

        (p, _, _, _), _ = jax.lax.scan(body, (p, zero, zero, key), jnp.arange(n_steps))
        L = chol(p)
        return p["m"], L @ L.T

    return run


# ---------------------------------------------------------------- NUTS (NumPyro)
def make_hmc(sc, T, sig, num_warmup=500, num_samples=750, num_chains=2,
             target_accept=0.9, max_depth=8):
    """NumPyro's NUTS through its functional API, compiled once per setting.

    (MCMC.run re-traces on every data set, which costs seconds each time.)
    """
    def potential_gen(logy):
        def potential(z):
            r = residuals(sc, z, logy, T, sig)
            return 0.5 * (r @ r + z @ z)
        return potential

    def one_chain(logy, init, key):
        init_kernel, sample_kernel = hmc(potential_fn_gen=potential_gen, algo="NUTS")
        state = init_kernel(init, num_warmup=num_warmup, dense_mass=True,
                            regularize_mass_matrix=False,  # default swamps narrow posteriors
                            target_accept_prob=target_accept, max_tree_depth=max_depth,
                            model_args=(logy,), rng_key=key)

        def body(st, _):
            st = sample_kernel(st, model_args=(logy,))
            return st, (st.z, st.diverging)

        _, (zs, div) = jax.lax.scan(body, state, None, length=num_warmup + num_samples)
        return zs[num_warmup:], div[num_warmup:]

    @jax.jit
    def run(logy, inits, key):
        keys = jax.random.split(key, num_chains)
        return jax.lax.map(lambda a: one_chain(logy, a[0], a[1]), (inits, keys))

    run.num_chains = num_chains
    return run


def hmc_dataset(run, logy, zmap, cov, seed):
    rng = np.random.default_rng(seed)
    scale = np.sqrt(np.clip(np.diag(cov), 1e-6, 1.0))
    init = zmap + 2.0 * scale * rng.standard_normal((run.num_chains, zmap.size))
    s, div = run(jnp.array(logy), jnp.array(init), jax.random.PRNGKey(seed))
    s = np.asarray(s)
    flat = s.reshape(-1, s.shape[-1])
    return flat, dict(rhat=np.asarray(split_gelman_rubin(s)),
                      ess=np.asarray(effective_sample_size(s)),
                      ndiv=int(np.sum(np.asarray(div))))
