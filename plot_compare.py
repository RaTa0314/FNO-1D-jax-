import argparse
import glob
import os

import matplotlib.pyplot as plt
import numpy as np

# blue, orange, green, purple that color-blind people can tell apart
colors = ["#257de0", "#f47230", "#00b894", "#7b2d8e"]


def find_seeds(name):
    # runs/<name> and runs/<name>_s0, runs/<name>_s1, ... if exp_discretization.py has finished there
    run_dirs = [os.path.join("runs", name), *glob.glob(os.path.join("runs", name + "_s[0-9]*"))]
    return [d for d in run_dirs if os.path.exists(os.path.join(d, "errors.npz"))]


def plot_compare(names, labels, title, save_path=None):
    _, ax = plt.subplots(figsize=(7, 3.8))
    line_ends = []
    for name, label, color in zip(names, labels, colors):
        run_dirs = find_seeds(name)
        errors = np.array([np.load(os.path.join(d, "errors.npz"))["errors"] for d in run_dirs])
        mean = errors.mean(axis=0)
        n_train = np.load(os.path.join(run_dirs[0], "u_train.npz"))["u0"].shape[-1]
        n_test = np.load(os.path.join(run_dirs[0], "u_test.npz"))["u0"].shape[-1]
        # exp_discretization.py downsamples the test data by 1, 2, 4, ...
        resolutions = n_test // 2 ** np.arange(len(mean))

        low, high = errors.min(axis=0), errors.max(axis=0)
        ax.fill_between(resolutions, low, high, color=color, alpha=0.13, linewidth=0)
        ax.plot(resolutions, mean, color=color, marker="o", markeredgecolor="white", label=label)
        line_ends.append((mean[0], label))

    ax.axvline(n_train, color="gray", linestyle="--", zorder=1)
    ax.set_ylim(bottom=0)
    top = ax.get_ylim()[1]
    ax.text(n_train * 1.07, 0.05 * top, f"training resolution ({n_train})", color="dimgray")
    # write each label at the right end of its line, lower if it would touch the label above
    y = np.inf
    for end, label in sorted(line_ends, reverse=True):
        y = min(end, y - 0.06 * top)
        ax.text(n_test * 1.1, y, label, va="center")

    ax.set_xscale("log", base=2)
    ax.set_xticks(resolutions, resolutions)
    ax.set_xlim(right=n_test * 1.07)  # the labels are outside, tight_layout makes room for them
    ax.set_xlabel("test resolution")
    ax.set_ylabel("relative L2 error")
    ax.set_title(title, loc="left", fontsize="medium")
    ax.grid(axis="y", color="gainsboro")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(loc="upper right", frameon=False)
    plt.tight_layout()
    if save_path is not None:
        plt.savefig(save_path, dpi=150)
    plt.show()


def main():
    parser = argparse.ArgumentParser(
        description="Plot the error at different resolutions for up to 4 models."
    )
    parser.add_argument(
        "--runs",
        nargs="+",
        required=True,
        help="run names under runs/, <name>_s0, <name>_s1, ... count as seeds of <name>",
    )
    parser.add_argument("--labels", nargs="+", help="names in the figure, default is --runs")
    parser.add_argument("--title", type=str, default="mean over seeds (shading: min to max)")
    parser.add_argument("--save", type=str, default=os.path.join("runs", "compare.png"))
    args = parser.parse_args()

    labels = args.labels if args.labels is not None else args.runs
    if len(args.runs) > len(colors):
        parser.error(f"at most {len(colors)} runs in one figure")
    if len(labels) != len(args.runs):
        parser.error("--labels needs one name for each run")
    for name in args.runs:
        if not find_seeds(name):
            parser.error(f"no errors.npz for {name}, run exp_discretization.py first")
    plot_compare(args.runs, labels, args.title, args.save)


if __name__ == "__main__":
    main()
