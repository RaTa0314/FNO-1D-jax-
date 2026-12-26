"""Tests for fno.py: parameter structure, forward shapes and FNO properties."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import fno

MODES, WIDTH, DEPTH = 8, 16, 2


def _smooth(n):
    x = jnp.arange(n) / n
    return jnp.sin(2 * np.pi * x) + 0.5 * jnp.cos(2 * np.pi * 3 * x)


def _init(positional_embedding=False, key=0):
    return fno.init_fno(jax.random.key(key), MODES, WIDTH, DEPTH, positional_embedding)


@pytest.mark.parametrize("pe", [False, True])
def test_params_are_float_arrays(pe):
    """Only trainable float arrays in params (no flags, no complex leaves)."""
    for leaf in jax.tree.leaves(_init(pe)):
        assert isinstance(leaf, jax.Array)
        assert jnp.issubdtype(leaf.dtype, jnp.floating)


def test_init_reproducible_with_same_key():
    a, b, c = _init(key=0), _init(key=0), _init(key=1)
    for u, v in zip(jax.tree.leaves(a), jax.tree.leaves(b)):
        np.testing.assert_array_equal(u, v)
    assert any(not np.allclose(u, v) for u, v in zip(jax.tree.leaves(a), jax.tree.leaves(c)))


@pytest.mark.parametrize("pe, in_channels", [(False, 1), (True, 2)])
def test_lifting_input_channels(pe, in_channels):
    """Positional embedding adds one input channel (u, x) to the lifting layer."""
    assert _init(pe)["lifting"][0]["W"].shape == (in_channels, 2 * WIDTH)


def test_spectral_param_count():
    """Each layer has one complex (width x width) matrix per kept mode."""
    small = fno.init_fno(jax.random.key(0), 8, WIDTH, DEPTH)
    big = fno.init_fno(jax.random.key(0), 16, WIDTH, DEPTH)
    n_small = sum(leaf.size for leaf in jax.tree.leaves(small))
    n_big = sum(leaf.size for leaf in jax.tree.leaves(big))
    assert n_big - n_small == DEPTH * 2 * WIDTH * WIDTH * (16 - 8)


@pytest.mark.parametrize("pe", [False, True])
@pytest.mark.parametrize("n", [32, 64, 65, 256])
def test_forward_shape(pe, n):
    out = fno.fno_forward(_init(pe), _smooth(n))
    assert out.shape == (n,)
    assert jnp.isrealobj(out)
    assert bool(jnp.all(jnp.isfinite(out)))


@pytest.mark.parametrize("pe", [False, True])
def test_jit_vmap(pe):
    xb = jax.random.normal(jax.random.key(1), (5, 64))
    out = jax.jit(jax.vmap(fno.fno_forward, in_axes=(None, 0)))(_init(pe), xb)
    assert out.shape == (5, 64)


@pytest.mark.parametrize("pe", [False, True])
def test_discretization_consistency(pe):
    """Same params and same smooth function on 64 and 256 points give nearly the same output."""
    params = _init(pe)
    coarse = fno.fno_forward(params, _smooth(64))
    fine = fno.fno_forward(params, _smooth(256))
    rel = float(jnp.linalg.norm(fine[::4] - coarse) / jnp.linalg.norm(coarse))
    assert rel < 0.05


def test_shift_equivariance_without_positional_embedding():
    """Every layer is a convolution or pointwise, so rolling the input rolls the output."""
    params = _init(False)
    u = jax.random.normal(jax.random.key(2), (64,))
    shifted = fno.fno_forward(params, jnp.roll(u, 5))
    np.testing.assert_allclose(shifted, jnp.roll(fno.fno_forward(params, u), 5), atol=1e-5)


def test_positional_embedding_breaks_shift_equivariance():
    """The model sees absolute position, so rolling the input no longer just rolls
    the output. This also checks that the x channel is actually used."""
    params = _init(True)
    u = jax.random.normal(jax.random.key(2), (64,))
    shifted = fno.fno_forward(params, jnp.roll(u, 5))
    rolled = jnp.roll(fno.fno_forward(params, u), 5)
    assert float(jnp.linalg.norm(shifted - rolled) / jnp.linalg.norm(rolled)) > 1e-3


@pytest.mark.parametrize("pe", [False, True])
def test_every_param_gets_gradient(pe):
    u0 = _smooth(64)
    grads = jax.grad(lambda p: jnp.sum(fno.fno_forward(p, u0) ** 2))(_init(pe))
    for path, leaf in jax.tree_util.tree_leaves_with_path(grads):
        name = jax.tree_util.keystr(path)
        assert bool(jnp.all(jnp.isfinite(leaf))), f"non-finite gradient in {name}"
        assert float(jnp.abs(leaf).sum()) > 0, f"zero gradient in {name}"


# ------------------------------------------------------------- channel MLP
def _init_mlp():
    return fno.init_fno(
        jax.random.key(0), MODES, WIDTH, DEPTH, channel_mlp=True, channel_mlp_skip=True
    )


def test_channel_mlp_keeps_other_params():
    """Turning the MLP on only adds parameters: the rest starts from the same values."""
    base, params = _init(), _init_mlp()
    assert len(params["channel_mlp"]) == len(params["channel_mlp_skip"]) == DEPTH
    for name in base:
        for u, v in zip(jax.tree.leaves(base[name]), jax.tree.leaves(params[name])):
            np.testing.assert_array_equal(u, v)


@pytest.mark.parametrize("n", [WIDTH, 64])
def test_channel_mlp_skip(n):
    """If the MLPs output zero, each layer is x -> g * x: one g per channel, x is the layer input.
    n = WIDTH is included because a g of shape (width,) would run without an error there."""
    params = _init_mlp()
    g = jnp.arange(1, WIDTH + 1)[:, None] / WIDTH
    for i in range(DEPTH):
        params["channel_mlp"][i][-1] = jax.tree.map(jnp.zeros_like, params["channel_mlp"][i][-1])
        params["channel_mlp_skip"][i] = {"W": g}
    h = fno.lifting_layer(params["lifting"], _smooth(n))
    h = g * jax.nn.gelu(g * h)  # DEPTH = 2, no activation after the last layer
    expected = fno.channel_mlp(params["proj"], h)[0]
    np.testing.assert_allclose(fno.fno_forward(params, _smooth(n)), expected, rtol=1e-4, atol=1e-5)


def test_channel_mlp_same_output_at_different_resolutions():
    params = _init_mlp()
    coarse = fno.fno_forward(params, _smooth(64))
    fine = fno.fno_forward(params, _smooth(256))
    assert float(jnp.linalg.norm(fine[::4] - coarse) / jnp.linalg.norm(coarse)) < 0.05
