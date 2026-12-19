import os
import pickle

import matplotlib.pyplot as plt
import numpy as np

import fno

sample_idx = 0
run_name = "test"
data_name = "test"
save_file = "pred_result_" + data_name + f"No{sample_idx}.png"

data_path = os.path.join("runs", data_name, "u_test.npz")

runs_dir = os.path.join("runs", run_name)
params_path = os.path.join(runs_dir, "params.pkl")
save_path = os.path.join(runs_dir, save_file)


def plot_result(params_path, data_path, sample_idx, save_path=None, downsample_rate=1):
    with open(params_path, "rb") as f:
        params = pickle.load(f)
    with np.load(data_path) as data:
        u0 = data["u0"]
        uT = data["uT"]
    x = u0[sample_idx, ::downsample_rate]
    y = uT[sample_idx, ::downsample_rate]
    y_pred = fno.fno_forward(params, x)
    grid = np.linspace(0, 1, y.shape[0], endpoint=False)

    plt.subplot(2, 1, 1)
    plt.plot(grid, y_pred, label="u_FNO")
    plt.plot(grid, y, label="u_solver", linestyle="--")
    plt.xlabel("x")
    plt.ylabel("u")
    plt.title("u_solver and u_FNO")
    plt.legend()

    plt.subplot(2, 1, 2)
    plt.plot(grid, y_pred - y)
    plt.xlabel("x")
    plt.ylabel("error")
    plt.title("u_FNO - u_solver")

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.show()


if __name__ == "__main__":
    plot_result(params_path, data_path, sample_idx, save_path, downsample_rate=1)
