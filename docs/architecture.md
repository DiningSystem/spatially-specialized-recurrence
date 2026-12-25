# Architecture and provenance

Upstream is [LouisCroix/looped-convnext](https://github.com/LouisCroix/looped-convnext), commit `ea713e58f043c0b5ac30017171861e45ecc1a122`. The local recognition files originate from that revision. `recognition/recurrent_cnn.py` changes only the data-loader import to support package imports. The official trainer adds SSR arguments, model construction and warm-start handling while retaining the original training loop. It validates class mappings and initializes EMA after DDP synchronization. The upstream loop evaluation script remains available for baseline use.

The upstream launcher defaults to kernel 3. The upstream model constructor defaults to kernel 7. The [baseline preset](../configs/baseline_looped_convnext.json) preserves the launcher architecture. All variants use the same selected preset and shared training configuration.

ARR1 gives distinct blocks per stage and ARR2 gives stage repetitions. A stage normally applies its entire block sequence on each pass. MIDLOOP changes the execution groups by placing the first and last blocks at the endpoints. The upstream `stage_execution_groups` function defines the actual order. Enabled stages form a contiguous prefix.

The V2 block applies depthwise convolution, channel LayerNorm, linear expansion, GELU, global response normalization, linear projection and stochastic depth before the residual addition. V2 has no separate residual scale in the upstream implementation. B0 uses the original model. The V1 baseline remains available with `--convnext-version 1`. SSR variants require V2.

The SSR stage uses immutable operator ID tables derived from the execution groups. The block policy indexes by distinct block, execution by application position, repetition by pass, and shared by stage. Non-spatial modules remain owned by the distinct block. Modulation pools the depthwise output and applies a bottleneck MLP to produce channelwise scale and offset before LayerNorm. Its final layer starts at zero. B4 copies every block application, including pointwise and normalization parameters, while leaving the stem, downsampling and head unchanged.

The converter maps every target tensor to a baseline tensor and leaves new modulation layers at identity initialization. For policies that merge unequal source kernels, conversion rejects the request by default. Explicit lossy conversion selects the first encountered source kernel. The FP32 equivalence tests use absolute tolerance 1e-6 and relative tolerance 1e-5. Relative error reporting divides by the baseline magnitude clamped at 1e-8.

The upstream root has no license file at this commit. No blanket license is asserted here. The upstream citation and source link are retained.

## FCMAE initialization

The FCMAE protocol maps a timm ConvNeXt V2 encoder to the local B0 model, then copies its weights into each SSR variant. The classifier is freshly initialized from the run seed. New modulation starts at the identity. Policies that merge distinct pretrained spatial kernels require explicit lossy initialization consent. The native Atto, Nano and Tiny depths are preserved. Layer-wise learning rates follow the original distinct block for every copied operator.
