# Runtime optimization — RT-DETR (RT-DETRv2-r18, COCO, 1088x1920)

_2026-12-07 · offline + server smoke check · code-loader 1.0.204_

**Priority: memory first** — the default: memory wins conflicts with runtime, because a smaller footprint usually also makes the run faster. In conflicts, a memory fix could cost up to 15% runtime; a runtime fix was kept only if it did not grow memory. Each part leads with memory only when there is memory pressure.

## Part 1 — Offline: your integration's code

### Summary

The model's own inference (about 540 ms per sample on this machine's CPU) is 95-96% of the expected runtime; all dataset code together (generation ~9 ms, metrics+loss ~1 ms, visualizers ~12-16 ms per visualized sample) is under 0.02x of it, and the user-code footprint is GREEN at about 0.45 GB per worker, so no lossless speed or memory change passed compare. The one kept change is a correctness fix: the first smoke evaluation failed because the server passes float16 ground truth to the metrics and losses; they now compute on float32 (outputs bit-identical locally).

- **No memory pressure** (memory status GREEN), so time leads this part.
- **Expected runtime:** 2270 s → 2282 s (+1%) for 4,000 samples, on this machine.
- **Memory per worker process:** 0.45 GB → 0.47 GB (status GREEN).
- **Model inference floor:** 834.275 ms per sample.
- **Changes kept:** 1 (1 correctness).

### Where the time goes

| block | before (per sample) | after (per sample) | share of the total (after) | × model floor |
|---|---|---|---|---|
| generation | 9.336 ms | 9.534 ms | 2% | 0.0× |
| inference | 544.395 ms | 544.038 ms | 95% | 0.7× |
| metrics | 0.936 ms | 0.948 ms | 0% | 0.0× |
| visualizers | 12.467 ms | 15.622 ms | 3% | 0.0× |
| start-up (once per worker) | 1.3 s | 1.2 s | 0% | - |
| **expected total** | 2270 s | 2282 s | 100% |  |

Expected total = 4,000 samples × (generation + inference + metrics) + 4,000 visualized samples × visualizers + start-up, from mean costs on this machine; P50–P99 per component are in Appendix 1.

### Where the memory goes (user code, one worker process)

- Status: **GREEN**
  - footprint 0.41-0.45 GB per worker against a 36 GB budget (this machine's RAM; server memory not known)

|  | before | after |
|---|---|---|
| footprint (peak) | 0.45 GB | 0.47 GB |
| held: imports | 0.26 GB | 0.25 GB |
| held: preprocess result | 0.00 GB | 0.00 GB |
| preprocess peak above what it keeps | 0.00 GB | 0.00 GB |
| held: caches and growth over the samples | 0.11 GB | 0.13 GB |
| unattributed (allocator / native) | 0.33 GB | 0.32 GB |

- The peak is set during: samples.
- budget 36 GB is this machine's RAM; the server's memory was not given

### What we changed

| # | change | type | runtime | memory | outputs | commit |
|---|---|---|---|---|---|---|
| 1 | Metrics and losses on float32 ground truth | correctness · catalog new | +0.5% expected runtime (noise) | 0.45 -> 0.47 GB per worker (noise) | bit-identical | `aac5301` |

The problem, evidence, equivalence check and trade-offs of each change are in Appendix 1.

### Trade-offs taken

Where memory and runtime pulled in different directions, and what was decided.

| change | memory | runtime | decision |
|---|---|---|---|
| Remove unused heavy imports (local copies of box_iou / xywh2xyxy / xyxy2xywh; lazy code_loader visualize and boto3 imports) | 0.45 -> 0.40 GB per worker (-11.5%, ~-52 MB) | -1.3% expected (start-up 1.28 -> 0.81 s per worker) | rejected by compare (exit 9): equivalent, but the memory drop is below max(5%, 64 MB); no runtime candidate to carry it |

### Remaining bottlenecks, ranked

**1. model inference (RT-DETRv2-r18 ONNX at 1088x1920, fixed batch 1)** — 95-96% of expected runtime · owner: irreducible

- Evidence: floor 834 ms/sample (batch 1, CPU); profile inference 539-574 ms/sample vs generation 7.9-10.9 ms/sample
- Why: Full-HD input through the detector on CPU; the fixed batch dimension of 1 also rules out batching on the server.

**2. memory: imports (torch, cv2, onnxruntime, code_loader; plus unused torchvision, pandas, matplotlib, boto3)** · owner: your integration

- Evidence: import holds 0.26 GB of the footprint; the unused packages are ~0.07 GB of it (measured by the rejected attempt)

Also in your integration:

- requirements.txt (what the server installs: ultralytics 8.1.47, torch 2.1.2) differs from the poetry environment used locally (ultralytics 8.4.22, torch 2.0.1), so local tests do not run the server's library versions; the float16 failure came from that gap.
- format_predictions squeezes and flattens the batch axis, so per_sample_metrics, detection_iou_loss and detection_f1_loss merge all samples of a batch into one and return one value; harmless only because this model is fixed at batch 1 (fit could not test batch 2).
- Unused heavy imports in every worker (torchvision, pandas, matplotlib via utils.general / utils.metrics / ultralytics / code_loader.plot_functions; boto3 for the off-by-default MinIO path): ~52 MB and ~0.5 s start-up per worker; below the acceptance floor.
- sample_metadata decodes the full image a second time for the sharpness value (2 file reads per sample, ~3-4 ms) — minor.
- Four GT encoders each rebuild the same 500x5 padded GT (0.1 ms total) — minor.
- leap.yaml carries a secretId that does not exist on a fresh server; `leap push --yes` then fails with EOF at the secret prompt when run non-interactively.

For Tensorleap:

- **Run inference on a GPU, or accept a re-exported dynamic-batch model: the evaluation is inference-bound** — evidence: inference 95-96% of expected runtime; fixed batch 1 — impact: inference time is the whole runtime; dataset code is ~2%
- **`leap push --yes` should not stop at the 'use a secret?' prompt when stdin is not a terminal (or offer a --no-secret flag)** — evidence: push failed with `ERRO EOF` after `Secret with id ... not found` — impact: unattended pushes to a new server fail

### Decisions for you

Options that would change outputs; none is applied without your consent.

| option | expected gain | what changes | decision |
|---|---|---|---|
| Re-export the ONNX model with a dynamic batch dimension | lets the server batch inference (fit measured only batch 1; on a GPU server batching is usually the largest lever) | a model re-export; outputs per sample should match but must be re-verified | not offered (unattended run): listed only |
| Lower the model input resolution (e.g. 640x640 or 544x960 instead of 1088x1920) | inference cost scales roughly with pixels: up to ~3-6x less inference and 25 MB -> a few MB input tensor per sample | changes predictions, metrics and every input-derived output; needs re-export | not offered (unattended run): listed only |
| FP16 or INT8-quantized ONNX model | faster inference and ~2-4x less model memory | changes predictions slightly | not offered (unattended run): listed only |
| Compute image_sharpness on the resized model input instead of re-reading the original file | removes the second image decode (~3-4 ms/sample, under 1% of runtime) | changes the image_sharpness metadata values | not offered (unattended run): listed only |

### Server check

A small smoke run on the Tensorleap server, to confirm the changed integration runs there: **FINISHED** (job `6b16e765c3a0c6e9bfd79655`, about 7 min (push 6b16e72ec3a0c6e9bfd7964b, evaluate 19:05-19:12)). smoke subset: 50 samples per state (strided), batch 1 (fixed model batch); project rt-detr-perf-optimized, version rt-detr-perf-smoke-20261207-fix; no out-of-memory kill and restart count 0 on every pod; one engine 'failed to download' storage error, not from the integration. The first smoke Evaluate (6b16e386c3a0c6e9bfd79635, original code) FAILED on float16 ground truth; fixed in aac5301.

### Not verified

- MinIO branches (download_annotations, download_file_if_missing) never ran: minio.enabled is false.
- The non_max_suppression branch of prediction_rows never runs (format_predictions always returns a (1, K, 6) array).
- Batch sizes above 1 were not exercised (the model rejects them).

### Appendix 1 — offline details

**Environment**

|  |  |
|---|---|
| RAM (GB) | 36.0 |
| batch support: model | error: InvalidArgument('[ONNXRuntimeError] : 2 : INVALID_ARGUMENT : Got invalid dimensions for input: images for the following indices\n index: 0 Got: 2 Expected: 1\n Please fix either the inputs/outputs or the model.') |
| code-loader | 1.0.204 |
| cpu cores | 14 |
| model | onnxruntime on CPU |
| model inference floor | 834.275 ms per sample (mean, batch 1, onnxruntime on CPU) |
| notes | Machine busy during measurements (load 4-10 on 14 cores; other jobs running) and it slept twice mid-run: two profile runs that spanned a sleep (003, 005) were discarded and the baseline was re-taken (run 006). The first smoke push needed two workarounds: the project had to be created first, and leap.yaml's secretId (unknown on this server) was removed for the push only. |
| platform | darwin-arm64 |
| recommended batch size | 1 (model resident 0.97 GB, +0.0 MB per sample in a batch) |
| server | local k3d (http://localhost:4589) |

**Component timings** (after the changes; per sample, and per call for the percentiles)

| block | component | mean/sample | P50/call | P90/call | P95/call | P99/call |
|---|---|---|---|---|---|---|
| visualizers | `image_visualizer` | 6.779 ms | 7.077 ms | 10.105 ms | 10.946 ms | 14.274 ms |
| visualizers | `bb_decoder` | 4.294 ms | 4.172 ms | 4.698 ms | 4.768 ms | 6.366 ms |
| visualizers | `pred_bb_decoder` | 4.175 ms | 3.983 ms | 4.446 ms | 4.755 ms | 7.962 ms |
| generation | `image` | 6.129 ms | 6.005 ms | 7.189 ms | 7.544 ms | 8.561 ms |
| generation | `metadata` | 3.011 ms | 2.919 ms | 4.059 ms | 4.459 ms | 5.309 ms |
| generation | other (4, each under 1% of the block) | 0.085 ms | - | - | - | - |
| metrics | `per_sample_metrics` | 0.520 ms | 0.622 ms | 0.843 ms | 0.919 ms | 1.121 ms |
| metrics | `detection_iou_loss` | 0.226 ms | 0.257 ms | 0.409 ms | 0.462 ms | 0.674 ms |
| metrics | `detection_f1_loss` | 0.202 ms | 0.218 ms | 0.365 ms | 0.442 ms | 0.655 ms |

**Each change in detail**

1. **Metrics and losses on float32 ground truth**

- **Problem:** The smoke Evaluate failed on the server: detection_iou_loss raised '"prod_out_cpu" not implemented for Half' (the server passes float16 ground truth; the server's ultralytics 8.1.47 box_iou does not cast to float, and torch has no CPU float16 prod), so the first metric calculation failed and the run was cancelled
- **Type:** correctness · catalog new
- **Change:** _batched_targets casts the targets to float32 before every metric and loss
- **Evidence:** Evaluate 6b16e386c3a0c6e9bfd79635 logs; reproduced locally with float16 targets and the 8.1.47 box_iou (same RuntimeError), passes after the fix
- **Equivalence:** bit-identical: 6048 values (tl_perf compare EQUIVALENT; exit 9 = no runtime gain, kept as a correctness fix)
- **Runtime:** evaluation fails on the server → metrics and losses run on float16 inputs (+0.5% expected runtime (noise))
- **Memory:** 0.45 -> 0.47 GB per worker (noise)
- **Trade-offs:** none measured
- **Commit:** `aac5301`

## Part 2 — Online diagnostics: not run

The online diagnostics run on the Tensorleap server only with your approval, and were not run. They measure where the time and memory go there: what sets the pace of each phase, the root causes, and whether the server's settings fit the run.

_Run files, in `tensorleap/runtime-optimization/`: `preflight.json` · `floor.json` · `fit.json` · `static.json` · `baseline/` · `runs/` · `score.json` · `compare.json` · `optimization-log.md`._
