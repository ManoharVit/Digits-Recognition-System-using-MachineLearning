# Phase 5 — CNN and lightweight inference protocol

Base: Phase 4 commit 34b87be. No web/API or Phase 6 work.
References:
- https://keras.io/api/models/model_saving_apis/export/
- https://keras.io/api/losses/probabilistic_losses/
- https://ai.google.dev/edge/litert/conversion/tensorflow/quantization/post_training_quantization
- https://ai.google.dev/edge/litert/conversion/tensorflow/quantization/post_training_integer_quant

## Frozen training screen
Use checksum-pinned MNIST, seed-42 fixed split: 48,000 fit, 6,000 validation,
6,000 calibration reserved, 10,000 official test. Original 34,826 parameters;
Adam, batch 32, max 50 epochs, validation-accuracy early stopping patience 5.
All three configurations use seed 42 and identical CPU thread settings:
CNN-00 categorical labels, CNN-01 integer labels with sparse loss, CNN-02
same sparse loss plus random rotation +/- 10 degrees and translation up
to 2 pixels in either axis (zero fill, bilinear). Augmentation occurs only
in the training dataset, not the exported model. Select by validation
accuracy, ties favor CNN-00 then CNN-01 then CNN-02. Freeze before official
test evaluation. Report all predeclared runs; no test-based selection.
This is a single-seed paired screening, not proof of multi-seed superiority.
No architecture enlargement, pruning, QAT or architecture search.

## Export
Save native .keras checkpoints and export selected model to SavedModel with
fixed single-image float32 input (1,28,28,1), normalized [0,1].
Export FP32 first, then FP16 weights (float32 I/O), then full integer
INT8 built-in ops with int8 input/output for 100, 300, 500 representative
training samples. Use fixed shuffled fit-index prefixes, record actual
indices. Optional conversion failures are recorded rather than hidden.
No representative sample from validation, calibration or official test.
Artifact manifest binds model identity, preprocessing version, hashes,
dataset, split and source commit. No arbitrary uploaded model loading.

## Runtime evaluation
Independent inference-only environment without TensorFlow or Keras.
Verify artifact size and hash before interpreter construction; load once.
Inspect input/output shapes, dtype and per-tensor quantization metadata.
Encode int8 with round(x/scale)+zero_point, clip before cast; dequantize
scores with (q-zero_point)*scale. Do not renormalize scores silently.
Reject unexpected shapes/types, nonfinite outputs and invalid scales.
Each interpreter is single-owner; concurrency belongs to Phase 6.
Fixed single-image interpreter, evaluate via sequential calls.
Benchmark 20 warmups, 5 x 200 validation single-image calls and 5 batches
of 200 sequential predictions (not vectorized batches). Record p50/p95,
throughput, load time, per-model file size, whole-process peak RSS.
Compare all exported candidates on same runtime runner against its FP32
export, and FP32 against saved selected Keras scores. FP32 requires max
absolute score error <=0.001 and >=99.9% class agreement on validation
and official test; selected CNN >=98.8% test. INT8 candidates require
validation loss <=0.3 pp, size reduction >=50%, warm p95 <50 ms. Choose
eligible INT8 by highest validation accuracy, tie smaller file, then
fewer representative samples; otherwise prefer FP32. Test gate verifies
the frozen candidate (<=0.3 pp loss and >=98.8% accuracy); if it fails,
fall back to FP32 as a release-safety decision, not retuning on test.
FP16 evaluated separately, not required for default selection.
Scores are not calibrated confidence. Reserve the calibration partition
for later confidence experiments; no OOD or external handwriting claim.

CI: six existing verification jobs, training/export job, independent
LiteRT job, read-only workflow. Record negative results. Model and full
timing artifacts retained by CI; commit durable result summaries.
