import os
import numpy as np
import pickle
import jax
import jax.numpy as jnp
import optax
import burgers
import fno

run_name = "test"
config = {
    #random
    "seed" : 0,
    #data
    "num_train" : 1000,
    "num_test" : 200,
    "n_data" : 256,
    "n_train" : 64,
    "nu" : 0.1,
    "t_final" : 1.0,
    "dt" : 1e-4,
    #model
    "modes" : 16,
    "width" : 32,
    "depth" : 4,
    #training
    "batch_size" : 20, 
    "epochs" : 300,
    "lr" : 1e-3
}

def batch_data(b, x, y):
    nb_x = x.shape[0]//b
    nb_y = y.shape[0]//b
    x_b = x[:nb_x * b].reshape(nb_x, b, *x.shape[1:])
    y_b = y[:nb_y * b].reshape(nb_y, b, *y.shape[1:])
    return x_b, y_b 

def random_order(key, x ,y):
    permut = jax.random.permutation(key, x.shape[0])
    x_random = x[permut]
    y_random = y[permut]
    return x_random, y_random

def random_batch(key, b, x, y):
    x_r, y_r = random_order(key, x, y)
    return batch_data(b, x_r, y_r)

def Loss(params, x, y):
    return fno.relative_l2(fno.fno_forward(params, x), y)

def batch_loss (params, x, y) :
    loss_every_batch = jax.vmap(Loss, in_axes = (None, 0, 0))(params, x, y)
    return jnp.mean(loss_every_batch, axis = 0)

def make_train_step(optimizer, loss_func):
    def step (params, x, y, opt_state):
        loss, grads = jax.value_and_grad(loss_func)(params, x, y)
        updates, new_opt_state = optimizer.update(grads, opt_state, params)
        return optax.apply_updates(params, updates), loss, new_opt_state
    return jax.jit(step)


def train (params, key, batch_size, lr, x, y, epochs) :
    opt = optax.adam(lr)
    opt_state = opt.init(params)
    step = make_train_step(opt, batch_loss)
    e_l = [] #epoch_losses
    for _ in range(epochs):
        key, subkey = jax.random.split(key)
        x_b, y_b = random_batch(subkey, batch_size, x, y)
        b_l = [] #batch_losses
        for t_x, t_y in zip(x_b, y_b) : 
            params, loss, opt_state = step(params, t_x, t_y, opt_state)
            b_l.append(loss)
        e_l.append(float(sum(b_l) / len(b_l)))
    return params, e_l
            

#main


def main():
    #dir
    run_dir = os.path.join("runs", run_name)
    os.makedirs(run_dir, exist_ok = True) #edit run name
    #random
    key = jax.random.key(config["seed"])
    keys = jax.random.split(key, 3)
    #data
    u0, uT = burgers.make_dataset(keys[0], config["num_train"] + config["num_test"], config["n_data"], config["nu"], config["t_final"], config["dt"])
    dsr = config["n_data"]//config["n_train"] #down sampling rate
    u0_train, uT_train = u0[:config["num_train"], ::dsr], uT[:config["num_train"], ::dsr]
    u0_test, uT_test = u0[config["num_train"]:], uT[config["num_train"]:]
    #model
    params = fno.init_fno(keys[1], config["modes"], config["width"], config["depth"])
    #train
    params, train_loss = train (params, keys[2], config["batch_size"], config["lr"], u0_train, uT_train, config["epochs"])
    test_loss = jax.vmap(Loss, in_axes = (None, 0, 0))(params, u0_test, uT_test)
    #save
    with open(os.path.join(run_dir, "params.pkl") , "wb") as f:
        pickle.dump(jax.tree.map(np.asarray, params), f)
    np.savez(os.path.join(run_dir, "u.npz"), u0 = np.asarray(u0), uT = np.asarray(uT))
    np.savez(os.path.join(run_dir, "train_loss.npz"), train_loss = np.asarray(train_loss))
    np.savez(os.path.join(run_dir, "test_loss.npz"), test_loss = np.asarray(test_loss))
            
        
if __name__ == "__main__":
    main()

