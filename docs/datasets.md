# Dataset preparation

Datasets are obtained separately under their owners' terms. The repository never downloads or commits images. Use the same prepared dataset for every run in a comparison.

## ImageNet-1K

1. Visit the [ImageNet download page](https://www.image-net.org/download.php). Sign in or request access as required and review the terms for ILSVRC2012.
2. Obtain the training images, validation images and classification development kit. Place the official archives together in a fresh directory.

```text
/data/imagenet/
  ILSVRC2012_devkit_t12.tar.gz
  ILSVRC2012_img_train.tar
  ILSVRC2012_img_val.tar
```

3. Install the optional data dependencies and extract using torchvision's ImageNet parsers. The parsers check official archive hashes and use the devkit to assign validation labels. Extraction requires substantial free disk space and can take a long time. The script refuses to overwrite existing `train/`, `val/` or `meta.bin` outputs.

```bash
python -m pip install -e ".[data]"
python -m ssr.prepare_imagenet --root /data/imagenet
python -m ssr.check_data --kind imagenet --root /data/imagenet --count-images
```

4. Confirm that both splits contain the same 1,000 WNID folders. The expected official counts are 1,281,167 training images and 50,000 validation images. The check reports counts when requested. Investigate any differences before a study.

```text
/data/imagenet/
  train/n01440764/*.JPEG
  train/...
  val/n01440764/*.JPEG
  val/...
```

Already prepared ImageFolder data can be used directly. Keep the class folder names identical across splits. Numeric folder IDs must start at zero and be contiguous. The trainer checks the mapping before training. Validation images downloaded as a flat archive need the official devkit labels for correct placement.

If extraction is interrupted, preserve the original archives and inspect the partial output. Prepare again in a fresh directory containing the original archives. The parser can take time to verify the large training archive.

## ADE20K semantic segmentation

1. Visit the [MIT ADE20K project](https://ade20k.csail.mit.edu/) and [Scene Parsing Benchmark](https://sceneparsing.csail.mit.edu/). Register or request access as required, and review the dataset terms.
2. Obtain the Scene Parsing Challenge 2016 archive, commonly named `ADEChallengeData2016.zip`. Extract it so the `images/` and `annotations/` directories sit directly under `ADEChallengeData2016/`.
3. Check the paired files.

```bash
python -m ssr.check_data --kind ade20k --root /data/ADEChallengeData2016
```

```text
/data/ADEChallengeData2016/
  images/training/*.jpg
  images/validation/*.jpg
  annotations/training/*.png
  annotations/validation/*.png
```

The segmentation loader maps labels 1–150 to 0–149 and ignores label 0 and out-of-range labels. Use the challenge annotations with matching image stems. The full ADE20K release has a different layout and requires preparation before use with this loader.

## Pretrained weights

For supervised fine-tuning, provide a trusted B0 checkpoint from this repository's upstream-compatible official trainer. Use the same checkpoint for each model within a seed. The [upstream project](https://github.com/LouisCroix/looped-convnext) links its model collection. Check the checkpoint format and architecture before using any external weights. The SSR converter expects the official trainer's `model`, `config` and optional `model_ema` fields. Raw FCMAE or unrelated checkpoint formats need a separate conversion.
