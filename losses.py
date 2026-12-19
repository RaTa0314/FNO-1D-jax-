import jax.numpy as jnp


def relative_l2(pred, true):
    return jnp.sqrt(jnp.sum((pred - true) ** 2) / jnp.sum(true**2))
