import argparse
import os
import pickle

import matplotlib.pyplot as plt
import numpy as np

import fno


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
    if save_path is not None:
        plt.savefig(save_path, dpi=150)
    plt.show()


def main():
    parser = argparse.ArgumentParser(
        description="Plot FNO prediction vs solver for one test sample."
    )
    parser.add_argument(
        "--run", type=str, default="default", help="run name under runs/ (model to load)"
    )
    parser.add_argument(
        "--data-run",
        type=str,
        default=None,
        help="run whose u_test.npz is used, default is the same as --run "
        "(use one data run to compare models on the same initial condition)",
    )
    parser.add_argument("--idx", type=int, default=0, help="index of the test sample")
    parser.add_argument(
        "--downsample", type=int, default=1, help="downsample rate of the test data"
    )
    args = parser.parse_args()

    data_run = args.data_run if args.data_run is not None else args.run
    run_dir = os.path.join("runs", args.run)
    save_file = f"pred_result_{data_run}_No{args.idx}.png"
    plot_result(
        params_path=os.path.join(run_dir, "params.pkl"),
        data_path=os.path.join("runs", data_run, "u_test.npz"),
        sample_idx=args.idx,
        save_path=os.path.join(run_dir, save_file),
        downsample_rate=args.downsample,
    )


if __name__ == "__main__":
    main()
