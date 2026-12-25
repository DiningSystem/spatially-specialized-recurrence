"""Download and export a timm FCMAE encoder on explicit request."""
import argparse
from pathlib import Path

import torch
import timm

from .fcmae import SCALES, file_sha256


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scale", choices=SCALES, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    model_id = f"convnextv2_{args.scale}.fcmae"
    model = timm.create_model(model_id, pretrained=True, num_classes=0)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"format": "ssr-fcmae-v1", "scale": args.scale, "model_id": model_id,
                "timm_version": timm.__version__, "encoder": model.state_dict()}, args.output)
    print(f"{args.output} SHA256 {file_sha256(args.output)}")


if __name__ == "__main__":
    main()
