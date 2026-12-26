import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
import numpy as np, jax.numpy as jnp, pytest
from idstudy import models as M
from idstudy.inference import lm, residuals
from structural import singular_ratios


def test_simulation_is_deterministic():
    a, b = (M.simulate(M.SCENARIOS["sir2"], 1, 1, 5) for _ in range(2))
    np.testing.assert_array_equal(a[0], b[0])
    np.testing.assert_array_equal(a[1], b[1])


@pytest.mark.parametrize("name", ["sir_sus", "lv_prey"])
def test_structurally_unidentifiable_is_rank_deficient(name):
    assert singular_ratios(M.SCENARIOS[name], 5).max() < 1e-10


@pytest.mark.parametrize("name", ["sir2", "sir_rep", "lv_full", "seir"])
def test_identifiable_has_full_rank(name):
    assert np.median(singular_ratios(M.SCENARIOS[name], 5)) > 1e-4


def test_least_squares_recovers_truth_without_noise():
    sc, T = M.SCENARIOS["sir2"], 30.0
    truth = jnp.array([0.7, -0.5])
    y = jnp.log(M.solve(sc, truth, T))
    z, _ = lm(lambda z: residuals(sc, z, y, T, 0.1), jnp.zeros(2), jnp.ones(2), 60)
    np.testing.assert_allclose(z, truth, atol=1e-4)
