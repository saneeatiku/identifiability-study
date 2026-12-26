"""ODE scenarios, priors and the shared forward solver.

Every parameter is inferred through an unconstrained variable z with a N(0,1) prior:
    theta = exp(mu + tau*z)      (positive parameters)
    theta = sigmoid(mu + tau*z)  (fractions)
All four inference methods therefore see exactly the same prior and likelihood.
"""
from dataclasses import dataclass
from typing import Callable

import numpy as np
import jax
import jax.numpy as jnp

N_OBS = 24        # observation times per data set, identical for every window
SUBSTEPS = 4      # RK4 steps between observations
NOISE = (0.02, 0.1, 0.3)   # sd of log-normal observation noise (assumed known)


@dataclass(frozen=True)
class Scenario:
    name: str
    params: tuple
    mu: tuple
    tau: tuple
    kind: tuple          # "log" or "logit"
    windows: tuple       # short, medium, long observation horizons
    n_state: int
    rhs: Callable        # (u, theta) -> du/dt
    u0: Callable         # (theta) -> initial state
    obs: Callable        # (u[..., n_state], theta) -> observed channels

    @property
    def dim(self):
        return len(self.params)

    def theta(self, z):
        eta = jnp.array(self.mu) + jnp.array(self.tau) * z
        logit = jnp.array([k == "logit" for k in self.kind])
        return jnp.where(logit, jax.nn.sigmoid(eta), jnp.exp(eta))


def _sir(u, b, g):
    s, i = u[0], u[1]
    return jnp.array([-b * s * i, b * s * i - g * i])


def _lv(u, th):
    a, b, g, d = th[0], th[1], th[2], th[3]
    x, y = u[0], u[1]
    return jnp.array([a * x - b * x * y, d * x * y - g * y])


def _seir(u, th):
    b, s_, g = th[0], th[1], th[2]
    s, e, i = u[0], u[1], u[2]
    return jnp.array([-b * s * i, b * s * i - s_ * e, s_ * e - g * i])


def logit(p):
    return float(np.log(p / (1 - p)))


_L = np.log
SIR_W = (6.0, 12.0, 30.0)
LV_W = (2.0, 6.0, 18.0)

SCENARIOS = {
    # 1. both rates unknown, everything else known: identifiable
    "sir2": Scenario("sir2", ("beta", "gamma"), (_L(.6), _L(.2)), (.25, .25),
                     ("log", "log"), SIR_W, 2,
                     lambda u, th: _sir(u, th[0], th[1]),
                     lambda th: jnp.array([0.995, 0.005]),
                     lambda u, th: u[..., 1:2]),
    # 2. unknown reporting fraction and seed: structurally identifiable, practically hard
    "sir_rep": Scenario("sir_rep", ("beta", "gamma", "rho", "i0"),
                        (_L(.6), _L(.2), logit(.4), _L(.005)), (.25, .25, .7, .5),
                        ("log", "log", "logit", "log"), SIR_W, 2,
                        lambda u, th: _sir(u, th[0], th[1]),
                        lambda th: jnp.array([1 - th[3], th[3]]),
                        lambda u, th: th[2] * u[..., 1:2]),
    # 3. additionally unknown susceptible fraction: structurally unidentifiable
    "sir_sus": Scenario("sir_sus", ("beta", "gamma", "rho", "i0", "s0"),
                        (_L(.7), _L(.2), logit(.4), _L(.005), logit(.8)),
                        (.25, .25, .7, .5, .7),
                        ("log", "log", "logit", "log", "logit"), SIR_W, 2,
                        lambda u, th: _sir(u, th[0], th[1]),
                        lambda th: jnp.array([th[4] * (1 - th[3]), th[3]]),
                        lambda u, th: th[2] * u[..., 1:2]),
    # 4. Lotka-Volterra, both species observed
    "lv_full": Scenario("lv_full", ("alpha", "beta", "gamma", "delta"),
                        (0., 0., 0., 0.), (.25, .25, .25, .25), ("log",) * 4, LV_W, 2,
                        _lv, lambda th: jnp.array([1.5, 0.7]),
                        lambda u, th: u[..., 0:2]),
    # 5. prey only, unknown initial predator: only beta*y0 is identifiable
    "lv_prey": Scenario("lv_prey", ("alpha", "beta", "gamma", "delta", "y0"),
                        (0., 0., 0., 0., _L(.7)), (.25, .25, .25, .25, .4),
                        ("log",) * 5, LV_W, 2,
                        _lv, lambda th: jnp.array([1.5, th[4]]),
                        lambda u, th: u[..., 0:1]),
    # HELD OUT: used only to test the frozen rule of thumb
    "seir": Scenario("seir", ("beta", "sigma", "gamma", "rho", "i0"),
                     (_L(.8), _L(.4), _L(.25), logit(.4), _L(.005)),
                     (.25, .25, .25, .7, .5),
                     ("log", "log", "log", "logit", "log"), (10.0, 20.0, 45.0), 3,
                     _seir,
                     lambda th: jnp.array([1 - 2 * th[4], th[4], th[4]]),
                     lambda u, th: th[3] * u[..., 2:3]),
}

DEV = ("sir2", "sir_rep", "sir_sus", "lv_full", "lv_prey")


def obs_times(T):
    return jnp.linspace(0.0, 1.0, N_OBS + 1)[1:] * T


def solve(sc, z, T):
    """RK4 solution at the observation times, returned as observed channels."""
    th = sc.theta(z)
    h = T / (N_OBS * SUBSTEPS)

    def step(u, _):
        k1 = sc.rhs(u, th)
        k2 = sc.rhs(u + 0.5 * h * k1, th)
        k3 = sc.rhs(u + 0.5 * h * k2, th)
        k4 = sc.rhs(u + h * k3, th)
        return jnp.clip(u + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4), 0.0, 1e4), None

    def block(u, _):
        u, _ = jax.lax.scan(step, u, None, length=SUBSTEPS)
        return u, u

    _, us = jax.lax.scan(block, sc.u0(th), None, length=N_OBS)
    return jnp.clip(sc.obs(us, th), 1e-10, 1e6)


def cell_seed(name, i_noise, i_win):
    return 20261225 + 1000 * list(SCENARIOS).index(name) + 10 * i_noise + i_win


def simulate(sc, i_noise, i_win, n):
    """Prior draws and data. Deterministic given (scenario, noise, window)."""
    rng = np.random.default_rng(cell_seed(sc.name, i_noise, i_win))
    z = rng.standard_normal((n, sc.dim))
    T, sig = sc.windows[i_win], NOISE[i_noise]
    f = np.asarray(jax.jit(jax.vmap(lambda zz: solve(sc, zz, T)))(jnp.array(z)))
    logy = np.log(f) + sig * rng.standard_normal(f.shape)
    return z, logy, T, sig
