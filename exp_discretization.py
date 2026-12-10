import os
import numpy as np
import train
import evaluate
import matplotlib.pyplot as plt


run_name = "exp_discretization"
down_sample_rates = 2**np.arange(7)
config = {
    #random
    "seed" : 0,
    #data
    "num_train" : 1000,
    "num_test" : 200,
    "n_data" : 2048,
    "n_train" : 64,
    "nu" : 0.01,
    "t_final" : 1.0,
    "dt" : 1e-4,
    #model
    "modes" : 16,
    "width" : 32,
    "depth" : 4,
    #training
    "batch_size" : 20, 
    "epochs" : 300,
    "lr" : 1e-3, 
    "lr_cos_decay" : True
}

def main():
    train.start_train(run_name, config)
    data_dir = os.path.join("runs", run_name)
    params_path = os.path.join(data_dir, "params.pkl")
    data_path = os.path.join(data_dir, "u_test.npz")
    errors = []
    for dsr in down_sample_rates :
        data_errors = evaluate.evaluate(params_path, data_path, dsr)
        single_data_error = data_errors.mean()
        errors.append(single_data_error)
        print(f"|resolution : {config["n_data"]//dsr} |error : {single_data_error:.5f}|")
    np.savez(os.path.join(data_dir, "errors.npz"), errors = np.asarray(errors))
    
    plt.plot(config["n_data"]//down_sample_rates, errors, marker = "o")
    plt.xlabel("resolution")
    plt.xscale("log", base = 2)
    plt.ylabel("relative L2 error")
    plt.ylim(bottom = 0)
    plt.title(f"Zero-shot discretization (trained at {config["n_train"]})")
    plt.savefig(os.path.join(data_dir, "exp_discretization.png"), dpi = 150)
    plt.show()


if __name__ == "__main__":
    main()
    print("exp finish!!!!!!!!!!!!")

    