# Optional test-set evaluation

After prediction, compute accuracy and macro-F1 on CPU using the **same official
`testing.h5`** used for inference. Its `label` dataset is read directly: no NPZ
conversion, GPU, checkpoints, or sensor-array reads are needed. This step performs
no training, selection, downloading, or uploading. It is optional for inference.

## Evaluate either ensemble

From the repository root, using the paths in
[REPRODUCE.md](REPRODUCE.md#inputs-and-environment), run your family's command:

```bash
uv run --frozen lcz-ensemble evaluate --family densenet \
  --scores outputs/densenet_predictions/ensemble_mean_scores.mat \
  --labels "$LCZ_DATA_DIR/testing.h5" --output outputs/densenet_evaluation.json

uv run --frozen lcz-ensemble evaluate --family dino_multichannel \
  --scores outputs/dino_multichannel_predictions/ensemble_mean_scores.mat \
  --labels "$LCZ_DATA_DIR/testing.h5" --output outputs/dino_multichannel_evaluation.json
```

`--family` chooses the historical reference, not the identity of an arbitrary
prediction file. Supply that family's ensemble mean, not a member's predictions.
No cross-family fusion is performed. Choose a new report path on reruns, or omit
`--output` to print only. Reports contain aggregate metrics, not individual labels
or predictions. `python -m scripts.eval.evaluate` accepts the same arguments.

## H5 inputs and order checks

The prediction MAT contains `scores` with shape `(24188,17)`, plus
`row_index_0_based` identifying `testing.h5` rows `0..24187` and
`class_id_0_based` identifying columns `0..16`. The exporters write these fields.
Missing, reordered, or duplicate IDs and invalid probabilities are rejected.
TXT predictions are not accepted because they lack row/class metadata.

The label input accepts `.h5` or `.hdf5` with a `label` dataset:

- Official one-hot labels `(24188,17)`: exactly one `1` per row, zeros elsewhere;
  column indices identify classes `0..16`.
- Class-first one-hot layout `(17,24188)` is normalized to N-first while keeping
  the order of the sample axis.
- Integer vector `(24188,)`: values must already be zero-based class IDs `0..16`.
  One-based numbering is never guessed or automatically converted.

H5 labels use the original file's sample-axis order and standard LCZ class order.
No extra metadata needs to be added to an official file. If root datasets named
`row_index_0_based` or `class_id_0_based` are present, they must be integer vectors
in canonical order (`0..24187` and `0..16`, respectively).

**These checks do not establish file provenance or detect labels shuffled without
corresponding metadata.** Use the same unmodified official test file as inference;
shape and encoding checks cannot prove that a different copy has identical sample
or class order. The JSON report states the H5 order assumptions explicitly.

## Optional NPZ labels

If `testing.h5` has no `label`, the command reports that labels are unavailable.
Provide ground truth separately in a local NPZ with these arrays instead:

| Array | Required content |
| --- | --- |
| `labels` | Integer class vector `(24188,)` with IDs `0..16`, or binary one-hot matrix `(24188,17)` with exactly one `1` per row |
| `row_index_0_based` | Integer vector `(24188,)`, exactly `0..24187` in original test-row order |
| `class_id_0_based` | Integer vector `(17,)`, exactly `0..16`; these also identify one-hot columns |

Pass that NPZ to the same `--labels` option. NPZ requires explicit IDs and N-first
labels; no transposition, numbering inference, or reordering is performed. The
label provider must establish correspondence to the original test rows. Do not
assign new `0..N-1` IDs after shuffling labels. Use an explicit conversion if your
source has one-based labels. No softmax is applied to either label format or the
supplied prediction probabilities.

Data and labels are user-supplied and are not uploaded or bundled. Keep local label
files outside the source repository and follow the applicable dataset terms;
H5, NPZ, and output files are Git-ignored.

## Metrics and historical comparison

Predicted classes are `argmax(scores, axis=1)` (ties choose the first class).
Accuracy is the fraction of correct predictions. Macro-F1 is the unweighted mean
over all 17 classes with `zero_division=0`; undefined class F1s contribute zero.
Both metrics are fractions in `[0,1]`.

The report includes the matching historical metrics from
[DenseNet](../results/recorded/densenet_official_test.json) or
[DINO multichannel](../results/recorded/dinov3_official_test.json), and
`difference_percentage_points = 100 * (new - historical)` for each metric.
Positive differences indicate higher new scores. These are descriptive
comparisons, meaningful only for the same 24,188 test samples and class mapping;
they are not pass/fail thresholds or proof of input/model identity.

Evaluation runs locally, not through an external benchmark server. Keep test
metrics separate from choosing members, stopping epochs, or fusion settings.
The historical scores are recorded results; this release has not been validated
by a fresh full GPU rerun. Evaluation code is checked with synthetic CPU fixtures,
not a new real-data accuracy measurement. See [RESULTS_AND_CODE.md](RESULTS_AND_CODE.md).
