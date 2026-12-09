# Model card — digitlab-cnn02-int8-300

Purpose: local experimental recognition of one handwritten digit 0–9.
Architecture: original 34,826-parameter CNN; augmented training,
seed 42, selection by validation only. Training 48,000 images,
validation 6,000, reserved calibration 6,000, separate official test 10,000.
MNIST source and checksum in loader.py; preprocessing contract 1.0.
See [Phase 5 evidence](../reports/lightweight/results.json).

INT8-300: 41,024 bytes; hash
b2d1ebb28f0949bd274bde9c8bf703f70574ac3674b4fbc8431bda7c75e1ac29.
FP32 fallback: 142,240 bytes; hash
c1d7788ff1c41567b95ee5f4b94869bdb08e6f02993317189dacceb73716cffa.
Input 1x28x28x1 int8, scale 0.003921568859368563, zero point -128;
output 1x10 int8, scale 0.00390625, zero point -128.
Native scores are dequantized without renormalization.
Validation accuracy 99.35%, test accuracy 99.30%, loss 0.02 pp vs FP32.
Reference P95 0.0648 ms; INT8 is smaller but slower than FP32 on that CPU.

Not for multi-digit OCR, identity verification, safety-critical decisions,
or unsupported handwriting domains. Raw score threshold 0.70 is a
provisional abstention rule, not calibrated uncertainty. No independent
writer-separated dataset was evaluated. Synthetic stress cases do not
establish real-world accuracy. No mobile-device benchmark or fairness
claim. Owner-approved distribution of the exact exports; see [model license](MODEL-LICENSE.md).
No independent legal determination of third-party rights.
