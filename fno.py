import jax
import jax.numpy as jnp


# initialize the parameters of the FNO model
# initial sigma = 1/sqrt((in + out)/2)
# todo : use jax.nn.initializers
def init_lift_layer(key, width, positional_embedding=False):
    keys = jax.random.split(key, 2)
    lift1 = {}
    if positional_embedding:
        lift1["W"] = jax.random.normal(keys[0], (2, 2 * width)) / jnp.sqrt(width)
    else:
        lift1["W"] = jax.random.normal(keys[0], (1, 2 * width)) / jnp.sqrt(width)
    lift1["b"] = jnp.zeros((2 * width, 1))
    lift2 = {}
    lift2["W"] = jax.random.normal(keys[1], (2 * width, width)) / jnp.sqrt(width * 3 / 2)
    lift2["b"] = jnp.zeros((width, 1))
    return [lift1, lift2]


def init_spectral_conv_layer(key, modes, width):
    keys = jax.random.split(key, 2)
    sc_l = {}
    # (mode, in_channel, out_channel)
    sc_l["W_re"] = jax.random.normal(keys[0], (modes, width, width)) / jnp.sqrt(width * 2)
    sc_l["W_im"] = jax.random.normal(keys[1], (modes, width, width)) / jnp.sqrt(width * 2)
    return sc_l


def init_fno_skip_layer(key, width):
    skip_l = {}
    skip_l["W"] = jax.random.normal(key, (width, width)) / jnp.sqrt(width)
    skip_l["b"] = jnp.zeros((width, 1))
    return skip_l


def init_channel_mlp_layer(key, width, depth):
    keys = jax.random.split(key, depth * 2)
    mlp_layers = []
    for i in range(depth):
        mlp_layer1 = {}
        mlp_layer1["W"] = jax.random.normal(keys[i], (width, width // 2)) / jnp.sqrt(width * 3 / 4)
        mlp_layer1["b"] = jnp.zeros((width // 2, 1))
        mlp_layer2 = {}
        mlp_layer2["W"] = jax.random.normal(keys[i + depth], (width // 2, width)) / jnp.sqrt(
            width * 3 / 4
        )
        mlp_layer2["b"] = jnp.zeros((width, 1))
        mlp_layers.append([mlp_layer1, mlp_layer2])
    return mlp_layers


def init_channel_mlp_skip_layer(width, depth):
    mlp_skip = []
    for i in range(depth):
        mlp_skip.append({"W": jnp.ones((width, 1))})
    return mlp_skip


def init_proj_layer(key, width):
    keys = jax.random.split(key, 2)
    proj1 = {}
    proj1["W"] = jax.random.normal(keys[0], (width, 2 * width)) / jnp.sqrt(width * 3 / 2)
    proj1["b"] = jnp.zeros((2 * width, 1))
    proj2 = {}
    proj2["W"] = jax.random.normal(keys[1], (2 * width, 1)) / jnp.sqrt(width)
    proj2["b"] = jnp.zeros((1, 1))
    return [proj1, proj2]


def init_fno(
    key, modes, width, depth, positional_embedding=False, channel_mlp=False, channel_mlp_skip=False
):
    keys = jax.random.split(key, 5)
    params = {}
    params["lifting"] = init_lift_layer(keys[0], width, positional_embedding)
    params["spectral_conv"] = [
        init_spectral_conv_layer(k, modes, width) for k in jax.random.split(keys[1], depth)
    ]
    # weights of fno_skip, the old name is kept so that saved params.pkl can still be loaded
    params["pointwise_conv"] = [
        init_fno_skip_layer(k, width) for k in jax.random.split(keys[2], depth)
    ]
    params["proj"] = init_proj_layer(keys[3], width)
    if channel_mlp:
        params["channel_mlp"] = init_channel_mlp_layer(keys[4], width, depth)
    if channel_mlp_skip:
        params["channel_mlp_skip"] = init_channel_mlp_skip_layer(width, depth)
    return params


# layers
def spectral_conv(x, sc):
    u_h = jnp.fft.rfft(x)[:, : sc["W_re"].shape[0]]
    u_hf = jnp.einsum("im, mio -> om", u_h, sc["W_re"] + sc["W_im"] * 1j)  # u_h(w,m) W(m,w,w)
    u_sc = jnp.fft.irfft(u_hf, n=x.shape[-1])
    return u_sc


def fno_skip(x, skip):
    u_skip = jnp.einsum("in, io -> on", x, skip["W"]) + skip["b"]
    return u_skip


def channel_mlp(params, x, activation=jax.nn.gelu):
    # pointwise MLP
    for param in params[:-1]:
        x = jnp.einsum("in, io -> on", x, param["W"]) + param["b"]
        x = activation(x)
    x = jnp.einsum("in, io -> on", x, params[-1]["W"]) + params[-1]["b"]
    return x


def lifting_layer(params, x):
    # lifting layer
    if params[0]["W"].shape[0] == 2:
        # positional embedding
        grid = jnp.linspace(0, 1, x.shape[-1], endpoint=False)[None, :]
        x = jnp.concatenate([x[None, :], grid], axis=0)  # (2, n)
        h = channel_mlp(params, x)  # (width, n)
    else:
        h = channel_mlp(params, x[None, :])  # (width, n)
    return h


def fno_layers(params, x):
    # FNO layers
    depth = len(params["spectral_conv"])
    for i in range(depth):
        h_sc = spectral_conv(x, params["spectral_conv"][i])
        h_skip = fno_skip(x, params["pointwise_conv"][i])
        h = h_sc + h_skip
        if i < depth - 1:  # no activation in the last layer
            h = jax.nn.gelu(h)
        if "channel_mlp" in params:
            h = channel_mlp(params["channel_mlp"][i], h)
            if "channel_mlp_skip" in params:
                h = h + params["channel_mlp_skip"][i]["W"] * x  # x: input of this layer
            if i < depth - 1:
                h = jax.nn.gelu(h)
        x = h
    return x


# forward pass of the FNO model
def fno_forward(params, x):
    h = lifting_layer(params["lifting"], x)
    h = fno_layers(params, h)
    output = channel_mlp(params["proj"], h)
    return output[0, :]
