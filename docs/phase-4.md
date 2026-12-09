# Phase 4 — classical optimization protocol

Frozen source reference: Phase 3 commit 8d5377d. Use verified MNIST,
seed-42 split (48k/6k/6k/10k), no calibration or CNN changes.
Research: https://numpy.org/doc/stable/reference/generated/numpy.argpartition.html
and https://scikit-learn.org/stable/modules/neighbors.html,
https://scikit-learn.org/stable/modules/svm.html,
https://scikit-learn.org/stable/modules/generated/sklearn.decomposition.PCA.html.
KD/ball trees deferred due to 784-dimensional features; approximate search
deferred to preserve exactness.

## Experiments

1. Paired 2,000 fit / 200 validation subset: Phase 3 naive vs vectorized
   full-sort, heap, deterministic partition, blocked exact and library KNN.
   Fixed K=3. Repeat batch prediction three times, median; warm single
   latency 20 calls x 5 repetitions. All custom predictions must match naive.
2. Full 48k fit / 6k validation / 10k test: blocked exact KNN K=3 and
   Phase 3 normalized library KNN, same CPU. Report disagreements rather
   than require library ties/rounding match. Use exact raw-pixel arithmetic.
   Compare K=3,5,7,9,15,19 on first 200 validation rows by repeated searches
   vs one top-19 search, assert identical predictions. No K retuning on test.
3. PCA KNN: randomized PCA 64 and 128 dimensions, fit on training only,
   K=3. Report validation accuracy and timing incl. transformation costs.
   Select one PCA dimension by validation accuracy (tie: smaller dimension)
   before test evaluation. No selection on test. Retain raw baseline.
4. SVM: paired original linear SVC C=1 vs LinearSVC, primal squared hinge,
   C in 0.01, 0.1, 1, 10, seed 42, max_iter 5000. Select by validation
   accuracy (tie: smaller C); report convergence warnings, iterations,
   individual fit time and total search cost. HOG + LinearSVC same C grid,
   28x28 window, 8x8 blocks, 4x4 stride/cells, 9 bins, unsigned gradients.
   Report feature extraction separately and end-to-end cost.
   Freeze each selected candidate before evaluating official test.

## Correctness and memory

Integer-valued squared distances are exact in float64 for 784 uint8
features. Rank by (distance, original fit-row index); equal votes choose
smallest class. Full sort and heap compare identical distance arrays.
Partition explicitly repairs ties at the Kth boundary. Blocked search
merges per-tile candidates using the same total order. Prefix reuse must
match independent searches. No full QxN matrix. Default B=32, T=4096.
Budget tracks conservative numeric work buffers (distance tiles, vectors,
selection scratch, candidates and block conversion); excludes stored fit
data, output arrays, Python/runtime/BLAS overhead. Reject configurations
above 64 MiB. Report process RSS separately; do not equate buffer budget
with whole-process memory.

## Gates

Custom subset parity; at least 2x measured speedup vs naive for selected
exact implementation; bounded buffers; library full comparison; PCA and
HOG measured; LinearSVC target 2x fit speedup with <=0.5 pp test accuracy
loss vs paired SVC (misses reported, not hidden). All tests and CI pass.
Save predictions, split manifest, metrics and model hashes; joblib only
trusted local outputs. Same-runner paired timings, separate jobs may
differ in hardware. No Phase 5 or merge. Negative findings are valid.
