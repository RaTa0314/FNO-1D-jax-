import argparse
import os

import matplotlib.pyplot as plt
import numpy as np


def plot_loss(run_dir, save_path=None):
    loss = np.load(os.path.join(run_dir, "train_loss.npz"))["train_loss"]

    plt.plot(loss)
    plt.xlabel("epoch")
    plt.ylabel("loss")
    plt.yscale("log")
    plt.title(f"{os.path.basename(run_dir)}/train_loss")
    if save_path is not None:
        plt.savefig(save_path, dpi=150)
    plt.show()


def main():
    parser = argparse.ArgumentParser(description="Plot the training loss of a run.")
    parser.add_argument(
        "--run", type=str, default="default", help="run name under runs/, default is default"
    )
    args = parser.parse_args()

    run_dir = os.path.join("runs", args.run)
    plot_loss(run_dir, save_path=os.path.join(run_dir, "train_loss.png"))


if __name__ == "__main__":
    main()
