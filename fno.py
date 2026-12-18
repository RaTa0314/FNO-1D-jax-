import jax
import jax.numpy as jnp


# initialize the parameters of the FNO model
# initial sigma = 1/sqrt((in + out)/2)
# todo : use jax.nn.initializers
def init_lift_layer(key, width):
    keys = jax.random.split(key, 2)
    lift1 = {}
    lift1["W"] = jax.random.normal(keys[0], (1, 2 * width)) / jnp.sqrt(width)
    lift1["b"] = jnp.zeros((2 * width, 1))
    lift2 = {}
    lift2["W"] = jax.random.normal(keys[1], (2 * width, width)) / jnp.sqrt(width * 3 / 2)
    lift2["b"] = jnp.zeros((width, 1))
    return [lift1, lift2]


def init_proj_layer(key, width):
    keys = jax.random.split(key, 2)
    proj1 = {}
    proj1["W"] = jax.random.normal(keys[0], (width, 2 * width)) / jnp.sqrt(width * 3 / 2)
    proj1["b"] = jnp.zeros((2 * width, 1))
    proj2 = {}
    proj2["W"] = jax.random.normal(keys[1], (2 * width, 1)) / jnp.sqrt(width)
    proj2["b"] = jnp.zeros((1, 1))
    return [proj1, proj2]


def init_spectral_conv_layer(key, modes, width):
    keys = jax.random.split(key, 2)
    sc_l = {}
    # (mode, in_channel, out_channel)
    sc_l["W_re"] = jax.random.normal(keys[0], (modes, width, width)) / jnp.sqrt(width * 2)
    sc_l["W_im"] = jax.random.normal(keys[1], (modes, width, width)) / jnp.sqrt(width * 2)
    return sc_l


def init_pointwise_conv_layer(key, width):
    pc_l = {}
    pc_l["W"] = jax.random.normal(key, (width, width)) / jnp.sqrt(width)
    pc_l["b"] = jnp.zeros((width, 1))
    return pc_l


def init_fno(key, modes, width, depth):
    keys = jax.random.split(key, 4)
    params = {}
    params["lifting"] = init_lift_layer(keys[0], width)
    params["spectral_conv"] = [
        init_spectral_conv_layer(k, modes, width) for k in jax.random.split(keys[1], depth)
    ]
    params["pointwise_conv"] = [
        init_pointwise_conv_layer(k, width) for k in jax.random.split(keys[2], depth)
    ]
    params["proj"] = init_proj_layer(keys[3], width)
    return params


# layers
def fourier_layer(x, sc, pc):
    # spec_conv
    u_h = jnp.fft.rfft(x)[:, : sc["W_re"].shape[0]]
    u_hf = jnp.einsum("im, mio -> om", u_h, sc["W_re"] + sc["W_im"] * 1j)  # u_h(w,m) W(m,w,w)
    u_sc = jnp.fft.irfft(u_hf, n=x.shape[-1])
    # pointwise_conv
    u_pc = jnp.einsum("in, io -> on", x, pc["W"]) + pc["b"]
    # u(w,n), W(w,w), (w, 1)
    return u_sc + u_pc


def pointwise_mlp(params, x, activation=jax.nn.gelu):
    for param in params[:-1]:
        x = jnp.einsum("in, io -> on", x, param["W"]) + param["b"]
        x = activation(x)
    x = jnp.einsum("in, io -> on", x, params[-1]["W"]) + params[-1]["b"]
    return x


# forward pass of the FNO model
def fno_forward(params, x):
    h = pointwise_mlp(params["lifting"], x[None, :])  # (width, n)
    for sc, pc in zip(params["spectral_conv"][:-1], params["pointwise_conv"][:-1]):
        h = fourier_layer(h, sc, pc)
        h = jax.nn.gelu(h)
    h = fourier_layer(h, params["spectral_conv"][-1], params["pointwise_conv"][-1])
    output = pointwise_mlp(params["proj"], h)
    return output[0, :]


def relative_l2(pred, true):
    return jnp.sqrt(jnp.sum((pred - true) ** 2) / jnp.sum(true**2))
