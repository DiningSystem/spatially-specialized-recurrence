# Analysis methods

The extractor records each actual block update as output minus input, in execution order. Pass IDs follow the upstream execution groups. Within-pass cosine averages distinct block pairs in the same pass; across-pass cosine averages pairs in different passes. A missing pair category is reported as null.

Each update is flattened and L2-normalized for cosine similarity. The Gram matrix uses temporally centered updates and is divided by its trace. Effective rank is the exponential entropy of the normalized singular values of the centered update matrix. A zero matrix has rank zero. Statistics are computed per image and averaged across the selected images. Heatmaps show mean matrices and example absolute channel-averaged updates.

Filter similarity averages corresponding-channel cosine similarities between depthwise kernels. The theoretical field reports the local convolutional path, ignoring global interactions from GRN and modulation. The empirical field uses the squared input gradient of a center feature's mean squared activation. The reported radius encloses 90 percent of gradient energy around the input center for the first image. These quantities answer different questions.

MACs count Conv2d and Linear multiply-accumulates, including repeated calls. The reported FLOPs estimate uses two operations per MAC and excludes other operators. Timing uses warmup and device synchronization around each repetition. The training measurement includes a forward and backward pass without an optimizer step. Peak CUDA allocation is measured during this pass. The saved nonparameter storage total is an estimate of tensors retained for backward, including inputs and any saved nonparameter tensors. It is not a complete allocator measurement.

Use the same device, precision, batch size, input size and software versions for comparisons. The benchmark defaults to FP32. Use `--precision bfloat16` for L40S AMP comparisons. Output records TF32 settings, GPU name and PyTorch version. Record GPU model, driver and power settings separately. Parameter count alone cannot predict latency.
