# Dataset preparation

Datasets are obtained separately under their owners' terms. Use the Hugging Face downloader below, the official archives, or the optional Ultralytics route. Use the same prepared dataset for every run in a comparison.

## ImageNet-1K from Hugging Face

The recommended route uses [ILSVRC/imagenet-1k](https://huggingface.co/datasets/ILSVRC/imagenet-1k). The dataset is gated. Sign in on that page, review and accept the ImageNet access terms, then authenticate on the machine that will download it. The terms restrict use to non-commercial research and education.

From the repository root, with the training environment active, run the following.

```bash
python -m pip install -e ".[hf,data]"
hf auth login
hf auth whoami
python -m ssr.prepare_hf --root /data/imagenet
python -m ssr.check_data --kind imagenet --root /data/imagenet --count-images
```

Use a read token authorized for the gated dataset. Keep tokens out of Git and shared logs. An existing `HF_TOKEN` environment variable can also authenticate the downloader.

The command streams the pinned Parquet revision and writes the original encoded images into `train/0000/` through `train/0999/` and `val/0000/` through `val/0999/`. These numeric folders preserve the dataset's class indices, which follow sorted ImageNet synset IDs. Uncommon image formats unsupported by ImageFolder are converted to PNG. The unlabeled test split is excluded.

Plan for about 1.3 million files and at least the space needed for the dataset images, plus filesystem overhead and any Hugging Face cache. The dataset card lists approximately 147 GB of training data and 7 GB of validation data before filesystem overhead. Use a volume with sufficient free space and inodes. The download can take a long time.

The output contains `.ssr-hf-imagenet.json` with the exact dataset revision. If interrupted, rerun the same command. The downloader streams from the beginning and skips existing files with matching sizes. It verifies split counts and class folders on completion. If a file differs in size, inspect it before removing it and retrying. A stale lock after a terminated process must be removed only after confirming no downloader is still running.

To download one split at a time, use `--splits train` or `--splits validation` with the same root. Use `--revision COMMIT` on a new root to select a specific revision. Training requires both splits. The downloader does not write images into Git. Use the same prepared directory for all baseline and SSR runs.

## ImageNet-1K from official archives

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

## Optional ImageNet download through Ultralytics

[Ultralytics documents](https://docs.ultralytics.com/datasets/classify/imagenet) the ILSVRC-2012 ImageNet-1K layout. Its [download script](https://github.com/ultralytics/ultralytics/blob/main/ultralytics/data/scripts/get_imagenet.sh) downloads and extracts the ImageNet archives and runs a validation sorting script. Review the script and ImageNet access terms first. The download is roughly 144 GB, and extraction needs additional free space. Access may fail if ImageNet restricts the download. The official archive method above remains available.

This route requires Bash, wget and tar. Linux is recommended. Install Ultralytics in a separate environment so it cannot change the training environment's PyTorch version. Run from the repository root with that environment active.

```bash
python -m venv /tmp/ssr-ultralytics-env
source /tmp/ssr-ultralytics-env/bin/activate
python -m pip install ultralytics
python -m pip show ultralytics
python -m ssr.prepare_ultralytics --root /data/imagenet --download
deactivate
source .venv/bin/activate
```

The destination must be a new directory named `imagenet`. The command invokes the installed Ultralytics downloader and its external scripts. It refuses to overwrite an existing directory. If a download fails, inspect the partial directory and preserve any archives you need before retrying in a fresh location.

Activate the training environment again and verify the result.

```bash
python -m ssr.check_data --kind imagenet --root /data/imagenet --count-images
```

Check for 1,000 matching classes and the official split counts. The downloader can leave a validation archive in the split directory. The trainer reads class subdirectories. Check the label assignments as well as counts, especially after an interrupted download. Use this one prepared directory for B0 and every SSR variant. Training still uses the shared PyTorch trainer.

## ADE20K semantic segmentation

ADE20K is an optional extension. The [Looped ConvNeXt paper](https://arxiv.org/html/2612.37755) reports ImageNet classification, DINO and class-conditional generation experiments. It does not report ADE20K segmentation.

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

For the paper-style FCMAE protocol, fetch a pretraining-only timm encoder for the chosen scale. The command contacts the timm model host. Review the model card and its terms before downloading.

```bash
python -m ssr.fetch_fcmae --scale tiny --output /checkpoints/convnextv2_tiny_fcmae.pt
```

To check the encoder mapping and initial B0�B4 output equivalence on CPU, run the following command with the same file.

```bash
python -m ssr.verify_fcmae --scale tiny --weights /checkpoints/convnextv2_tiny_fcmae.pt --repeats late
```

The supported scales are `atto`, `nano` and `tiny`. The exported bundle records the model ID and timm version. Alternatively, supply a trusted timm-format ConvNeXt V2 FCMAE state dictionary in `.pt` or `.safetensors` format. The loader checks tensor names and shapes. Raw Meta training checkpoints with a different naming scheme require conversion first. Classification heads, when present, are discarded and a new seeded head is initialized.

Use the same encoder file for all models in a cohort. The launcher records its SHA-256. See the [README](../README.md) for complete FCMAE commands. The separate `finetune` protocol accepts a trusted supervised B0 checkpoint from this repository's trainer. It runs a 30-epoch warm-start schedule and is distinct from the paper's FCMAE setting.
