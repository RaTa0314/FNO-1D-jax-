import json
import os
import pickle

import jax
import jax.numpy as jnp
import numpy as np
import optax

import burgers
import fno
import losses


def batch_data(batch_size, x, y):
    nb_x = x.shape[0] // batch_size
    nb_y = y.shape[0] // batch_size
    x_b = x[: nb_x * batch_size].reshape(nb_x, batch_size, *x.shape[1:])
    y_b = y[: nb_y * batch_size].reshape(nb_y, batch_size, *y.shape[1:])
    return x_b, y_b


def shuffle(key, x, y):
    permut = jax.random.permutation(key, x.shape[0])
    x_random = x[permut]
    y_random = y[permut]
    return x_random, y_random


def shuffled_batches(key, b, x, y):
    x_r, y_r = shuffle(key, x, y)
    return batch_data(b, x_r, y_r)


def loss_fn(params, x, y):
    return losses.relative_l2(fno.fno_forward(params, x), y)


def batch_loss(params, x, y):
    loss_every_batch = jax.vmap(loss_fn, in_axes=(None, 0, 0))(params, x, y)
    return jnp.mean(loss_every_batch, axis=0)


def make_train_step(optimizer, loss_func):
    def step(params, x, y, opt_state):
        loss, grads = jax.value_and_grad(loss_func)(params, x, y)
        updates, new_opt_state = optimizer.update(grads, opt_state, params)
        return optax.apply_updates(params, updates), loss, new_opt_state

    return jax.jit(step)


def train(params, key, batch_size, lr, x, y, epochs, lr_cos_decay=None):
    schedule = lr
    if lr_cos_decay is True:
        schedule = optax.cosine_decay_schedule(
            init_value=lr, decay_steps=epochs * (x.shape[0] // batch_size)
        )

    opt = optax.adam(schedule)
    opt_state = opt.init(params)
    step = make_train_step(opt, batch_loss)
    e_l = []  # epoch_losses
    for _ in range(epochs):
        key, subkey = jax.random.split(key)
        x_b, y_b = shuffled_batches(subkey, batch_size, x, y)
        b_l = []  # batch_losses
        for t_x, t_y in zip(x_b, y_b):
            params, loss, opt_state = step(params, t_x, t_y, opt_state)
            b_l.append(loss)
        e_l.append(float(sum(b_l) / len(b_l)))
    return params, e_l


def run(config):
    # dir
    run_dir = os.path.join("runs", config["run_name"])
    os.makedirs(run_dir, exist_ok=True)
    # save config
    with open(os.path.join(run_dir, "config.json"), "w") as f:
        json.dump(config, f, indent=4)
    # random
    key = jax.random.key(config["seed"])
    keys = jax.random.split(key, 3)
    # data
    u0, uT = burgers.make_dataset(
        keys[0],
        config["num_train"] + config["num_test"],
        config["grid_data"],
        config["nu"],
        config["t_final"],
        config["dt"],
    )
    dsr = config["grid_data"] // config["grid_train"]  # down sampling rate
    u0_train, uT_train = u0[: config["num_train"], ::dsr], uT[: config["num_train"], ::dsr]
    u0_test, uT_test = u0[config["num_train"] :], uT[config["num_train"] :]
    # initialize model params
    params = fno.init_fno(
        keys[1],
        config["modes"],
        config["width"],
        config["depth"],
        config["positional_embedding"],
        config["channel_mlp"],
        config["channel_mlp_skip"],
    )
    # train
    params, train_loss = train(
        params,
        keys[2],
        config["batch_size"],
        config["lr"],
        u0_train,
        uT_train,
        config["epochs"],
        config["lr_cos_decay"],
    )
    test_loss = jax.vmap(loss_fn, in_axes=(None, 0, 0))(params, u0_test, uT_test)
    # save
    with open(os.path.join(run_dir, "params.pkl"), "wb") as f:
        pickle.dump(jax.tree.map(np.asarray, params), f)
    np.savez(os.path.join(run_dir, "u_train.npz"), u0=np.asarray(u0_train), uT=np.asarray(uT_train))
    np.savez(os.path.join(run_dir, "u_test.npz"), u0=np.asarray(u0_test), uT=np.asarray(uT_test))
    np.savez(os.path.join(run_dir, "train_loss.npz"), train_loss=np.asarray(train_loss))
    np.savez(os.path.join(run_dir, "test_loss.npz"), test_loss=np.asarray(test_loss))
