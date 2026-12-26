"""Inverse PINN with a Gauss-Newton Laplace posterior over (weights, parameters).

States are log u(t) = log u0(z) + tau * net(2*tau - 1), tau = t/T, so initial
conditions hold exactly.  Residual blocks:
    data     (log y - log obs(u)) / sigma
    physics  (d log u / d tau - T f(u)/u) / sigma_r
    priors   z ~ N(0,1),  w ~ N(0, W_SD^2)
The z-marginal of (J'J + prior precision)^-1 is the interval estimate.
"""
import numpy as np
import jax
import jax.numpy as jnp

from .models import obs_times

WIDTH = 16
N_COL = 60
W_SD = 3.0


def shapes(n_state):
    return [(WIDTH, 1), (WIDTH,), (WIDTH, WIDTH), (WIDTH,), (n_state, WIDTH), (n_state,)]


def unpack(w, n_state):
    out, k = [], 0
    for s in shapes(n_state):
        n = int(np.prod(s))
        out.append(w[k:k + n].reshape(s))
        k += n
    return out


def init_weights(n_state, rng):
    parts = []
    for s in shapes(n_state):
        if len(s) == 2:
            parts.append(rng.standard_normal(s).ravel() / np.sqrt(s[1]))
        else:
            parts.append(rng.uniform(-1, 1, s))
    return np.concatenate(parts)


def net(w, x, n_state):
    W1, b1, W2, b2, W3, b3 = unpack(w, n_state)
    h = jnp.tanh(W1[:, 0] * x + b1)
    h = jnp.tanh(W2 @ h + b2)
    return W3 @ h + b3


def make_pinn(sc, T, sig, sigma_r=0.1, max_iter=600):
    d, ns = sc.dim, sc.n_state
    nw = sum(int(np.prod(s)) for s in shapes(ns))
    t_obs = obs_times(T) / T
    t_col = jnp.linspace(0.0, 1.0, N_COL)
    prec = jnp.concatenate([jnp.full(nw, 1 / W_SD ** 2), jnp.ones(d)])

    def res(p, logy):
        w, z = p[:nw], p[nw:]
        th = sc.theta(z)
        logu0 = jnp.log(sc.u0(th))
        logu = lambda tau: logu0 + tau * net(w, 2 * tau - 1, ns)
        pred = jax.vmap(logu)(t_obs)
        ob = jnp.clip(sc.obs(jnp.exp(pred), th), 1e-12, 1e12)
        data = ((logy - jnp.log(ob)) / sig).ravel()

        def phys(tau):
            v, dv = jax.jvp(logu, (tau,), (1.0,))
            u = jnp.exp(jnp.clip(v, -30, 10))
            return (dv - T * sc.rhs(u, th) / u) / sigma_r

        return jnp.concatenate([data, jax.vmap(phys)(t_col).ravel()])

    def cost(p, logy):
        r = res(p, logy)
        return 0.5 * (r @ r + jnp.sum(prec * p * p))

    @jax.jit
    def run(logy, p0):
        def cond(c):
            _, lam, _, it, small = c
            return (it < max_iter) & (small < 8) & (lam < 1e12)

        def body(c):
            p, lam, f, it, small = c
            r = res(p, logy)
            J = jax.jacrev(res)(p, logy)
            g = J.T @ r + prec * p
            H = J.T @ J + jnp.diag(prec)
            cand = p - jnp.linalg.solve(H + lam * jnp.eye(p.size), g)
            fc = cost(cand, logy)
            ok = jnp.isfinite(fc) & (fc < f)
            small = jnp.where(ok, jnp.where(f - fc < 1e-4, small + 1, 0), small)
            return (jnp.where(ok, cand, p), jnp.where(ok, lam / 3, lam * 5).clip(1e-6, 1e13),
                    jnp.where(ok, fc, f), it + 1, small)

        p, lam, f, it, _ = jax.lax.while_loop(cond, body, (p0, 1.0, cost(p0, logy), 0, 0))
        J = jax.jacrev(res)(p, logy)
        H = J.T @ J + jnp.diag(prec)
        cov = jnp.linalg.inv(H)[nw:, nw:]
        phys_rms = jnp.sqrt(jnp.mean(res(p, logy)[logy.size:] ** 2)) * sigma_r
        return p[nw:], jnp.diag(cov), it, phys_rms

    def init(seed):
        rng = np.random.default_rng(seed)
        return jnp.array(np.concatenate([init_weights(ns, rng), np.zeros(d)]))

    return run, init
