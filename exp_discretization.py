import argparse
import json
import os

import matplotlib.pyplot as plt
import numpy as np

import evaluate
import trainer

downsample_rates = 2 ** np.arange(7)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        type=str,
        default="configs/default.json",
        help="full path of the config file, default is configs/default.json",
    )
    args = parser.parse_args()
    config_path = args.config
    with open(config_path, "r") as f:
        config = json.load(f)
    trainer.run(config)
    data_dir = os.path.join("runs", config["run_name"])
    params_path = os.path.join(data_dir, "params.pkl")
    data_path = os.path.join(data_dir, "u_test.npz")
    errors = []
    for dsr in downsample_rates:
        data_errors = evaluate.evaluate(params_path, data_path, dsr)
        single_data_error = data_errors.mean()
        errors.append(single_data_error)
        print(f"|resolution : {config['grid_data'] // dsr} |error : {single_data_error:.5f}|")
    np.savez(os.path.join(data_dir, "errors.npz"), errors=np.asarray(errors))

    plt.plot(config["grid_data"] // downsample_rates, errors, marker="o")
    plt.xlabel("resolution")
    plt.xscale("log", base=2)
    plt.ylabel("relative L2 error")
    plt.ylim(bottom=0)
    plt.title(f"Zero-shot discretization (trained at {config['grid_train']})")
    plt.savefig(os.path.join(data_dir, "exp_discretization.png"), dpi=150)
    plt.show()


if __name__ == "__main__":
    main()
    print("exp finish!!!!!!!!!!!!")
