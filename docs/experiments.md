# Experiment design

B1 is the main contribution. Use B0 and B1 block as a sharing control. Upstream already has distinct depthwise kernels per block, so this comparison cannot establish a benefit from additional spatial specialization. B1 execution supplies independent spatial kernels at each repeated application. B3 execution tests the interaction with modulation. Compare B2 against B0 to isolate modulation, and B4 to assess the cost and accuracy of full untying.

| Group | Runs |
|---|---|
| main | B0, B1 block, B1 execution, B2, B3 block, B3 execution, B4 |
| operators | Shared, block, repetition and execution spatial policies |
| stages | Stage 1, 2, 3, 4, 3+4 and all using block policy |
| stages_execution | Same stage selections using execution policy |
| kernels | Kernel sizes 3, 5 and 7 |
| modulation | B2 and B3 block |
| matched | B0 controls matched to B1 execution by parameters or Conv/Linear MACs |

Run scratch, supervised warm-start and FCMAE fine-tuning separately. The paper's FCMAE experiments use the native ConvNeXt V2 encoder depths at each scale. The `fcmae` protocol uses one shared encoder file, a fresh seeded classifier, the same optimizer and layer decay for every variant, and scale-specific settings from Appendix B. Copies of a block inherit its layer-wise learning rate. Keep the scale, repeat schedule, precision, batch and data fixed within each comparison. The 30-epoch `finetune` protocol starts from a supervised B0 checkpoint. Keep ARR1, ARR2, data, augmentation, optimizer, schedule and effective batch fixed in primary comparisons. Matching controls intentionally vary architecture. The matcher evaluates the original B0 configuration and single-stage changes of one distinct block or one repetition. It records the relative mismatch and number of candidates. Expand the search in `ssr/matching.py` if the mismatch is too large for the planned comparison.

The collector uses best validation raw top-1 for scratch and best validation EMA top-1 for FCMAE and supervised warm-start. It reports sample standard deviation across seeds and retains both measurements in the run CSV. Selection on validation data can introduce bias. Use a held-out evaluation set for final claims where available. Partial runs are included with their completed epoch counts, so check these before reporting.

The `upstream` preset preserves the pinned launcher's kernel-3 architecture. The `research` preset uses kernel 7. Both retain the same ARR1 and ARR2. Run each comparison within one preset. Use `ssr.audit` to check completed runs and recorded settings. The audit compares recorded dataset sizes and paths. It cannot verify image contents or detect changes to files at the same path.

ADE20K is an optional extension beyond the paper. Use the same B0 checkpoint with `ssr.segmentation --variant` to initialize B0 through B4. The decoder is seeded independently of the encoder. Keep the seed, image size, batch, learning rate and epoch budget identical. Each run records the source checkpoint hash and settings. The provided decoder is a lightweight multiscale decoder with fixed architecture. Report mIoU and pixel accuracy over valid labels. The implementation uses square resizing and horizontal flips for training and deterministic square resizing for validation.

No training results are prefilled. Compare task performance with update diversity and measured systems costs. Higher diversity alone does not establish a better representation.
