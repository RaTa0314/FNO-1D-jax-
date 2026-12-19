import argparse
import json

import trainer

if __name__ == "__main__":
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
    print("Finish!!!!!!!!")
