"""Check a local FCMAE encoder and initial B0–B4 equivalence on CPU."""
import argparse
import json

import timm
import torch

from .fcmae import SCALES, REPEATS, file_sha256, initialize_fcmae, read_encoder, timm_to_baseline
from .models import SSRSpec, build_model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scale", choices=SCALES, required=True)
    parser.add_argument("--weights", required=True)
    parser.add_argument("--repeats", choices=REPEATS, default="late")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(42)
    recipe = SCALES[args.scale]
    kwargs = dict(convnext_version=2, conv_model=recipe["model"], kernel_size=7, num_classes=5)
    x = torch.randn(1, 3, 64, 64)
    reference = timm.create_model(f"convnextv2_{args.scale}.fcmae", pretrained=False, num_classes=0).eval()
    state = read_encoder(args.weights, args.scale)
    reference.load_state_dict(state, strict=False)
    original = build_model(recipe["depths"], (1, 1, 1, 1), **kwargs).eval()
    timm_to_baseline(state, original, args.scale)
    with torch.no_grad():
        expected = reference.forward_head(reference.forward_features(x), pre_logits=True)
        actual = original.forward_features(x)[0]
        torch.testing.assert_close(actual, expected, atol=2e-5, rtol=2e-4)
    results = {"scale": args.scale, "sha256": file_sha256(args.weights),
               "encoder_max_abs_error": (actual - expected).abs().max().item(), "variants": {}}
    del original, reference, state
    baseline = build_model(recipe["depths"], REPEATS[args.repeats], **kwargs).eval()
    initialize_fcmae(baseline, args.weights, args.scale, 42)
    with torch.no_grad():
        expected = baseline(x)[0]
    for variant, policy in (("B1", "block"), ("B1", "execution"), ("B2", "block"),
                            ("B3", "execution"), ("B4", "block")):
        model = build_model(recipe["depths"], REPEATS[args.repeats],
                            spec=SSRSpec(variant, (3, 4), policy), **kwargs).eval()
        initialize_fcmae(model, args.weights, args.scale, 42)
        with torch.no_grad():
            actual = model(x)[0]
        torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-5)
        results["variants"][f"{variant}_{policy}"] = (actual - expected).abs().max().item()
        del model
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
