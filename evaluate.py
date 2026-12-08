import os
import numpy as np
import pickle
import jax
import fno

# load u.npz, params.pkl
# calculate loss


def evaluate(params_path, data_path, down_sample_rate = 1):
    with open(params_path, "rb") as f:
        params = pickle.load(f)
    with np.load(data_path) as data :
        u0 = data["u0"]
        uT = data["uT"]
    x = u0[..., ::down_sample_rate]
    y = uT[..., ::down_sample_rate]
    y_pred = jax.vmap(fno.fno_forward, in_axes = (None, 0))(params, x)
    return jax.vmap(fno.relative_l2, in_axes = (0,0))(y_pred, y)
