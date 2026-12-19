"""Tests for burgers.py: initial conditions, solver physics and dataset generation."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import burgers

NU = 0.1


def _x(n):
    return jnp.arange(n) / n


@pytest.mark.parametrize("n", [64, 65])
def test_ic_shape_and_zero_mean(n):
    u0 = burgers.sample_initial_condition(jax.random.key(0), n)
    assert u0.shape == (n,)
    assert jnp.isrealobj(u0)
    assert abs(float(u0.mean())) < 1e-5


def test_ic_reproducible_with_same_key():
    a = burgers.sample_initial_condition(jax.random.key(1), 64)
    b = burgers.sample_initial_condition(jax.random.key(1), 64)
    c = burgers.sample_initial_condition(jax.random.key(2), 64)
    np.testing.assert_array_equal(a, b)
    assert not np.allclose(a, c)


def test_heat_limit():
    """Tiny amplitude -> nonlinear term negligible -> each mode decays as exp(-nu w^2 t)."""
    u0 = 1e-4 * jnp.sin(2 * np.pi * 2 * _x(64))
    uT = burgers.solve_burgers(u0, NU, 0.1, 1e-4)
    exact = u0 * np.exp(-NU * (2 * np.pi * 2) ** 2 * 0.1)
    np.testing.assert_allclose(uT, exact, rtol=1e-2, atol=1e-8)


def test_advection_direction():
    """u = c + small perturbation: the perturbation travels right with speed c."""
    c, eps, t = 1.0, 1e-3, 0.1
    x = _x(64)
    u0 = c + eps * jnp.sin(2 * np.pi * x)
    uT = burgers.solve_burgers(u0, NU, t, 1e-4)
    exact = c + eps * np.exp(-NU * (2 * np.pi) ** 2 * t) * np.sin(2 * np.pi * (x - c * t))
    err = float(jnp.linalg.norm(uT - exact) / jnp.linalg.norm(exact - c))
    assert err < 1e-2


def test_conserves_mean_and_dissipates_energy():
    u0 = burgers.sample_initial_condition(jax.random.key(3), 64) + 0.3
    u_half = burgers.solve_burgers(u0, NU, 0.5, 1e-4)
    u_one = burgers.solve_burgers(u0, NU, 1.0, 1e-4)
    np.testing.assert_allclose(float(u_one.mean()), float(u0.mean()), atol=1e-5)
    energy = [float(jnp.mean((u - u0.mean()) ** 2)) for u in (u0, u_half, u_one)]
    assert energy[0] > energy[1] > energy[2] > 0


def test_grid_convergence():
    """The same smooth initial condition solved on 64 and 256 points gives the same function."""

    def f(x):
        return 0.5 * jnp.sin(2 * np.pi * x) + 0.3 * jnp.cos(2 * np.pi * 3 * x)

    coarse = burgers.solve_burgers(f(_x(64)), NU, 0.5, 1e-4)
    fine = burgers.solve_burgers(f(_x(256)), NU, 0.5, 1e-4)
    np.testing.assert_allclose(fine[::4], coarse, atol=2e-5)


def test_make_dataset():
    u0, uT = burgers.make_dataset(jax.random.key(0), 6, 64, NU, 0.05, 1e-4)
    assert u0.shape == (6, 64) and uT.shape == (6, 64)
    assert not np.allclose(u0[0], u0[1])
    np.testing.assert_allclose(
        uT[2], burgers.solve_burgers(u0[2], NU, 0.05, 1e-4), rtol=1e-4, atol=1e-6
    )
    again, _ = burgers.make_dataset(jax.random.key(0), 6, 64, NU, 0.05, 1e-4)
    np.testing.assert_array_equal(u0, again)
