import argparse
from pathlib import Path

import torch


def convert_weights(checkpoint_path, output_path):
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    generator_state = {
        name.removeprefix("generator."): value
        for name, value in checkpoint["state_dict"].items()
        if name.startswith("generator.")
    }
    with Path(output_path).open("xb") as output_file:
        torch.save(generator_state, output_file)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint")
    parser.add_argument("output")
    args = parser.parse_args()
    convert_weights(args.checkpoint, args.output)
