"""Tests for losses.py and trainer.py: loss values, batching, training loop and a full run."""

import json
import os
import pickle

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import fno
import losses
import trainer


# ------------------------------------------------------------------ losses
def test_relative_l2():
    t = jnp.sin(2 * np.pi * jnp.arange(64) / 64)
    assert jnp.shape(losses.relative_l2(t, t)) == ()
    np.testing.assert_allclose(losses.relative_l2(t, t), 0.0, atol=1e-7)
    np.testing.assert_allclose(losses.relative_l2(3 * t, t), 2.0, rtol=1e-5)
    np.testing.assert_allclose(losses.relative_l2(jnp.zeros(64), t), 1.0, rtol=1e-5)


# ----------------------------------------------------------------- batching
def test_batch_data_drops_remainder():
    x = jnp.arange(10 * 4).reshape(10, 4)
    x_b, y_b = trainer.batch_data(3, x, x + 100)
    assert x_b.shape == (3, 3, 4) and y_b.shape == (3, 3, 4)
    np.testing.assert_array_equal(x_b.reshape(-1, 4), x[:9])


def test_shuffle_keeps_pairs_aligned():
    x = jnp.arange(20, dtype=jnp.float32).reshape(10, 2)
    x_s, y_s = trainer.shuffle(jax.random.key(0), x, 2 * x)
    np.testing.assert_array_equal(y_s, 2 * x_s)
    assert not np.array_equal(x_s, x)
    np.testing.assert_array_equal(np.sort(x_s[:, 0]), x[:, 0])


# ------------------------------------------------------------ training loop
def test_train_fits_simple_operator():
    """Sanity check: learn u -> -shift(u), a linear operator. Loss must drop a lot."""
    keys = jax.random.split(jax.random.key(2), 16)
    x = jnp.arange(64) / 64
    u0 = jnp.stack(
        [
            (1 + jax.random.uniform(k)) * jnp.sin(2 * np.pi * (x + jax.random.uniform(k)))
            for k in keys
        ]
    )
    target = -jnp.roll(u0, 5, axis=-1)
    params = fno.init_fno(jax.random.key(0), 8, 16, 2)
    _, loss = trainer.train(params, jax.random.key(1), 8, 3e-3, u0, target, 150)
    assert len(loss) == 150
    assert loss[-1] < 0.1 * loss[0], f"loss went from {loss[0]:.3f} to {loss[-1]:.3f}"


# --------------------------------------------------------------- full run
@pytest.mark.parametrize("mlp", [False, True])
def test_run_saves_outputs(tmp_path, monkeypatch, mlp):
    """trainer.run with a tiny config writes every output file with the expected shapes."""
    monkeypatch.chdir(tmp_path)
    config = {
        "run_name": "tiny",
        "seed": 0,
        "num_train": 8,
        "num_test": 4,
        "grid_data": 128,
        "grid_train": 32,
        "nu": 0.1,
        "t_final": 0.01,
        "dt": 1e-3,
        "modes": 4,
        "width": 8,
        "depth": 2,
        "batch_size": 4,
        "epochs": 2,
        "lr": 1e-3,
        "lr_cos_decay": True,
        "positional_embedding": False,
        "channel_mlp": mlp,
        "channel_mlp_skip": mlp,
    }
    trainer.run(config)

    run_dir = os.path.join("runs", "tiny")
    with open(os.path.join(run_dir, "config.json")) as f:
        assert json.load(f) == config
    with open(os.path.join(run_dir, "params.pkl"), "rb") as f:
        assert ("channel_mlp" in pickle.load(f)) == mlp
    with np.load(os.path.join(run_dir, "u_train.npz")) as d:
        assert d["u0"].shape == (8, 32) and d["uT"].shape == (8, 32)
    with np.load(os.path.join(run_dir, "u_test.npz")) as d:
        assert d["u0"].shape == (4, 128) and d["uT"].shape == (4, 128)
    assert np.load(os.path.join(run_dir, "train_loss.npz"))["train_loss"].shape == (2,)
    assert np.load(os.path.join(run_dir, "test_loss.npz"))["test_loss"].shape == (4,)
