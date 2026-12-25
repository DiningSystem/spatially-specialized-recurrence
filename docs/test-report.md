# Test report

Python 3.11.6, PyTorch 2.8.0+cpu, torchvision 0.23.0+cpu.

Generated with `python -m ssr.test_report`.

| Test | Result |
|---|---|
| `tests.test_analysis::test_update_analysis_and_fields` | passed |
| `tests.test_analysis::test_systems_and_matching` | passed |
| `tests.test_analysis::test_ade_decoder_and_metrics` | passed |
| `tests.test_fcmae::test_timm_encoder_equivalence` | passed |
| `tests.test_fcmae::test_fcmae_common_initialization_and_layers` | passed |
| `tests.test_fcmae::test_fcmae_dry_run_and_smoke` | passed |
| `tests.test_fcmae::test_native_scale_mapping[nano]` | passed |
| `tests.test_fcmae::test_native_scale_mapping[tiny]` | passed |
| `tests.test_fcmae::test_fcmae_checkpoint_resume` | passed |
| `tests.test_models::test_baseline_equivalence_and_shapes[B0]` | passed |
| `tests.test_models::test_baseline_equivalence_and_shapes[B1]` | passed |
| `tests.test_models::test_baseline_equivalence_and_shapes[B2]` | passed |
| `tests.test_models::test_baseline_equivalence_and_shapes[B3]` | passed |
| `tests.test_models::test_baseline_equivalence_and_shapes[B4]` | passed |
| `tests.test_models::test_operator_indexing_and_sharing[shared-1]` | passed |
| `tests.test_models::test_operator_indexing_and_sharing[block-2]` | passed |
| `tests.test_models::test_operator_indexing_and_sharing[repetition-2]` | passed |
| `tests.test_models::test_operator_indexing_and_sharing[execution-4]` | passed |
| `tests.test_models::test_lossy_policy_requires_consent` | passed |
| `tests.test_models::test_pointwise_identity_audit[B0]` | passed |
| `tests.test_models::test_pointwise_identity_audit[B1]` | passed |
| `tests.test_models::test_pointwise_identity_audit[B2]` | passed |
| `tests.test_models::test_pointwise_identity_audit[B3]` | passed |
| `tests.test_models::test_pointwise_identity_audit[B4]` | passed |
| `tests.test_models::test_gradients[B1]` | passed |
| `tests.test_models::test_gradients[B2]` | passed |
| `tests.test_models::test_gradients[B3]` | passed |
| `tests.test_models::test_gradients[B4]` | passed |
| `tests.test_models::test_checkpointing_gradients` | passed |
| `tests.test_models::test_optimizer_ema_resume` | passed |
| `tests.test_models::test_cpu_amp` | passed |
| `tests.test_models::test_cpu_ddp` | skipped — Installed Gloo cannot initialize on this host: makeDeviceForHostname(): unsupported gloo device |
| `tests.test_models::test_flop_count_same_for_static_specialization` | passed |
| `tests.test_models::test_upstream_evaluation` | passed |
| `tests.test_prepare_hf::test_write_and_resume_split` | passed |
| `tests.test_prepare_hf::test_formats_and_invalid_rows` | passed |
| `tests.test_prepare_hf::test_cli_download_and_resume_with_mock_hub` | passed |
| `tests.test_prepare_hf::test_login_required` | passed |
| `tests.test_prepare_hf::test_hf_iterable_image_feature` | passed |
| `tests.test_seg_comparison::test_segmentation_uses_same_source_and_decoder` | passed |
| `tests.test_training::test_upstream_training_conversion_and_resume` | passed |
| `tests.test_workflow::test_cuda_preflight` | passed |
| `tests.test_workflow::test_prepare_requires_archives_and_preserves_outputs` | passed |
| `tests.test_workflow::test_dataset_checks` | passed |
| `tests.test_workflow::test_upstream_l40s_dry_run` | passed |
| `tests.test_workflow::test_fairness_audit` | passed |
| `tests.test_workflow::test_runner_cpu_smoke` | passed |
