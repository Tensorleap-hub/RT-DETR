# RT-DETR runtime optimization log

## Phase 0
- Branch `test-integration-local-optimized` from `test-integration-local` (d9307b6). Uncommitted local edits (leap_config.yaml dataset_path, export_onnx.py, scripts/create_mock_dataset.py) are kept out of every commit (selective `git add`).
- preflight: exit 0. python 3.10.14 darwin-arm64, 14 cores, 36 GB; code-loader 1.0.204 (grouped_preprocess available); states train 3000 / val 500 / test 500; model onnxruntime CPU, fixed batch 1. WARN machine busy (load ~10 on 14 cores) -> timings noisy.
- perf_preflight.sh: exit 0 (local server http://localhost:4589). Note: it tries to source a missing `compat_check.sh` (prints "No such file", non-fatal).

## Phase 1
- floor: batch 1 only (fixed-batch ONNX): 834 ms/sample mean (CPU floor).
- fit: model resident 0.97 GB; batch 1 fits; batch support check could not run (the model rejects batch 2), so metric/loss batch support is unverified by fit.
- Memory symptom: the request says "optimize the runtime and memory" with no complaint -> `--memory-symptom none`. Priority: memory (default).

## Phase 2 (static)
See static.json. Main tells: metadata re-decodes the image the input encoder decodes (A); four GT encoders rebuild the same padded GT (A, tiny); heavy imports (ultralytics for box_iou, YOLOv5 utils.general -> pandas/torchvision/matplotlib, code_loader visualize -> matplotlib, boto3 for an off-by-default MinIO path) (M1); format_predictions merges the batch axis, so metrics/loss return one value for a batch > 1 (D; unreachable with this fixed-batch-1 model).

## Phase 3 (baseline, run 001; machine busy, load 9-10 on 14 cores)
- generation 10.9 ms/sample (input 6.4, metadata 4.1, GT 0.1), inference 562 ms/sample (CPU), metrics+loss 1.1 ms, visualizers 18.8 ms per visualized sample, startup 1.29 s/worker.
- Shares: inference 95%, visualizers 3%, generation 2%. Every dataset component is < 0.02x inference -> all runtime candidates "minor".
- Memory GREEN: footprint 0.41 GB/worker (import 0.26 GB). M1 unused: torchvision (alone 191 MB, 0.87 s), pandas 53 MB, matplotlib 38 MB, boto3 24 MB.
- Preprocess itself is 20-55 ms (3 COCO JSONs); the 1.29 s startup is imports.

## Phase 4M
### Attempt 1: replace ultralytics box_iou + utils.general helpers with verbatim local copies (removes torchvision, pandas, ultralytics)
- Local copies checked against the originals on 3,000 random inputs (torch float32/float64, numpy float32/float64, empty sets): 0 mismatches.
- run 002: outputs EQUIVALENT (6048 values). Import held 0.26 -> 0.20 GB, but footprint 0.41 -> 0.42 GB (sample growth 0.05 -> 0.13 GB; memory-pass noise 14.8%). Runtime -2.9% (startup 1.29 -> 0.91 s, generation 10.9 -> 8.1 ms: busy machine).
- compare --objective memory: exit 9 (needs -0.06 GB). Reverted with tl_perf restore.
- Observation: score sized torchvision at 0.19 GB, but that "import alone" figure includes torch, which the integration still needs; the real drop was ~0.06 GB.
- Attempt 2 (combined M1: local helpers + lazy code_loader visualize import + lazy boto3): first profile (run 003) stopped at 17:23 before a planned machine sleep; discarded.
- Attempt 2 run 004 (17:49-17:58, no sleep gap, load 4.2): EQUIVALENT; import held 0.26 -> 0.19 GB; startup 1.29 -> 0.69 s/worker; footprint 0.41 -> 0.40 GB (-2.1%; samples phase 0.05 -> 0.12 GB). compare --objective memory exit 9, with a warning that the baseline was taken under load 9.3 vs 4.2 now. Restored.
- Baseline re-taken under the current load (`profile --set-baseline`, original code) to judge attempt 2 fairly.
- First re-take (run 005) spanned two machine sleeps (gaps 126 s and 488 s): stopped and discarded.
- Re-taken baseline run 006 (18:16-18:26, no gap, load 7.7): generation 9.3 ms, inference 544 ms, metrics 0.9 ms, visualizers 12.5 ms, startup 1.28 s; footprint 0.45 GB (noise 5.4%), import 0.26 GB. Outputs identical to the original baseline code (same code).
- Attempt 2 re-applied and profiled against it (run 007).
- Attempt 2 run 007 (18:26-18:35, no gap, load 4.4): EQUIVALENT (6048 values); footprint 0.45 -> 0.40 GB (-11.5%, about -52 MB; import held 0.26 -> 0.19 GB); startup 1.28 -> 0.81 s/worker; generation 9.3 -> 7.9 ms; expected runtime -1.3%. compare --objective memory exit 9: below the max(5%, 64 MB) floor. Reverted (tl_perf restore). Three measurements of this M1 candidate, none accepted -> stop on it.

## Phase 4R
- No runtime candidate is worth it: every dataset component is < 0.02x the (CPU) inference and < 10% of expected runtime; startup:preprocess is imports (preprocess proper is 20-55 ms). Loop stops with no change.
- Phase 4 result: no accepted code change.

## Phase 5
Not offered (unattended run). Options listed in the report only: none applied.

## Phase 6A (smoke, unattended -> mode smoke, authorized_by_user false)
- Code pushed = the original integration (no accepted change) plus a strided cap of 50 samples per state (`images[::len//50][:50]`), not committed.
- Batch 1: the ONNX model has a fixed batch dimension of 1 (fit: batch 2 rejected by the model).
- Project `rt-detr-perf-optimized` did not exist on the local server: created with `leap projects create`.
- First pushes failed: (1) unknown project name; (2) leap.yaml's secretId does not exist on this server, and `leap push` prompts "use a secret?" and dies with EOF under `--yes` with no TTY. Worked around by removing secretId from leap.yaml for the push only (restored afterwards; the integration only reads the secret when MinIO is enabled, which it is not).
- Push job 6b16e1d9c3a0c6e9bfd79629 (version rt-detr-perf-smoke-20261207, versionId 6b16e1d9c3a0c6e9bfd79626), chained Evaluate requested at batch 1. Cap removed with tl_perf restore after the push job appeared.

## Smoke Evaluate 1 FAILED -> correctness fix
- Evaluate 6b16e386c3a0c6e9bfd79635 FAILED after ~2 min: `Module.Loss - Exception occurred in loss detection_iou_loss: "prod_out_cpu" not implemented for 'Half'`, then "First metric calculation failed". The server passes ground truth to metrics/losses as float16; the server installs requirements.txt (ultralytics 8.1.47, torch 2.1.2), whose box_iou has no `.float()`; torch has no CPU float16 prod. The local poetry env has ultralytics 8.4.22 (box_iou casts to float) and code-loader 1.0.204 without float16 metric simulation, so the local test never sees it. No out-of-memory or worker restart in the logs.
- Reproduced locally (float16 targets + the 8.1.47 box_iou): same RuntimeError on the original code; passes with the fix.
- Fix: `_batched_targets` casts targets to float32 (`np.asarray(targets, dtype=np.float32)`). run 009: compare EQUIVALENT (6048 values bit-for-bit), runtime +0.5%, footprint 0.45 -> 0.47 GB (noise) -> exit 9 (no gain). Kept as a correctness fix (kind correctness, catalog new): the platform run fails without it. Visualizers checked locally with float16 inputs: OK.
- Second smoke push 6b16e72ec3a0c6e9bfd7964b (version rt-detr-perf-smoke-20261207-fix; `-o ... -u metric --no-wait` is refused by the CLI, so a new version name was used). Evaluate 6b16e765c3a0c6e9bfd79655 FINISHED (19:05-19:12). Logs: restart count 0 on all pods, no out-of-memory; one engine "failed to download" storage error (engine-side).
