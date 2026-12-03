# Optional test-set evaluation

Run this **after** predicting with one of the two final ensembles. This CPU-only
step computes accuracy and macro-F1 from new predictions and user-supplied labels,
then compares with the corresponding historical result. It performs no training,
member selection, downloading, or uploading. It is not required for inference.

## Inputs and alignment

Use `ensemble_mean_scores.mat` from the family's prediction directory. The MAT
must contain `scores` with shape `(24188, 17)`, `row_index_0_based` identifying
`testing.h5` rows `0..24187`, and `class_id_0_based` identifying columns `0..16`.
The exporter already writes these fields. TXT predictions are not accepted here
because they lack explicit row/class IDs. Scores must be finite probabilities.

Provide a local **NPZ** with these three arrays:

| Array | Required content |
| --- | --- |
| `labels` | Integer class vector `(24188,)` with zero-based IDs `0..16`, or binary one-hot matrix `(24188,17)` with exactly one `1` per row |
| `row_index_0_based` | Integer vector `(24188,)`, exactly `0..24187` in the same canonical `testing.h5` row order |
| `class_id_0_based` | Integer vector `(17,)`, exactly `0..16`; for one-hot labels these identify the columns |

Both files' declared row/class mappings are checked. Missing IDs, reordered or
duplicate rows, incompatible counts, invalid labels, and reordered classes are
rejected. There is no automatic transposition, one-based label conversion,
label reordering, or softmax applied to the supplied probabilities.

These checks verify **declared alignment**, not the authenticity of the labels
or sensor samples. The label provider must establish the correct correspondence
to the same original test rows used for inference. Do not assign new `0..N-1`
IDs after shuffling labels. A one-based source must be explicitly converted to
zero-based IDs before packing; its numbering is never inferred.

## Prepare your own label file

If your copy of `testing.h5` includes its `label` dataset in the original row
order, the following example packages those labels locally. Otherwise, obtain
row-aligned ground truth separately and prepare the same NPZ structure.
No label file is supplied by this repository.

Run from the repository root, using the data path from
[REPRODUCE.md](REPRODUCE.md#inputs-and-environment):

```bash
export LCZ_TEST_LABELS="$HOME/datasets/LCZ42/test_labels.npz"

uv run --frozen python - <<'PY'
import os
from pathlib import Path

import h5py
import numpy as np

with h5py.File(Path(os.environ["LCZ_DATA_DIR"]) / "testing.h5", "r") as source:
    labels = source["label"][()]
if labels.shape not in ((24188,), (24188, 17)):
    raise ValueError("Prepare N-first labels in original testing.h5 row order")
output = Path(os.environ["LCZ_TEST_LABELS"])
output.parent.mkdir(parents=True, exist_ok=True)
with output.open("xb") as handle:
    np.savez(handle, labels=labels, row_index_0_based=np.arange(24188),
             class_id_0_based=np.arange(17))
PY
```

Choose an unused label output path. The packing example preserves source values;
the evaluation command validates their numbering and one-hot encoding. Keep
labels outside the source repository; NPZ files and outputs are also Git-ignored.
Follow the applicable dataset terms. Do not upload labels or sensor data.

## Evaluate either ensemble

Run only the command for the family whose predictions you generated:

```bash
uv run --frozen lcz-ensemble evaluate --family densenet \
  --scores outputs/densenet_predictions/ensemble_mean_scores.mat \
  --labels "$LCZ_TEST_LABELS" --output outputs/densenet_evaluation.json

uv run --frozen lcz-ensemble evaluate --family dino_multichannel \
  --scores outputs/dino_multichannel_predictions/ensemble_mean_scores.mat \
  --labels "$LCZ_TEST_LABELS" --output outputs/dino_multichannel_evaluation.json
```

`--family` chooses the historical reference; it does not identify which model
produced an arbitrary input MAT. Supply the corresponding family's ensemble mean,
not a member's predictions. No cross-family fusion is performed.
Use a new report path on reruns, or omit `--output` to print the JSON only.
Reports contain aggregate metrics, not individual labels or predictions.
`python -m scripts.eval.evaluate` accepts the same evaluation arguments.

## Metrics and historical comparison

Predicted classes are `argmax(scores, axis=1)` (ties choose the first class).
Accuracy is the fraction of correct predictions. Macro-F1 is the unweighted mean
over the fixed 17-class universe, using `zero_division=0`; undefined class F1s
contribute zero. Both metrics are reported as fractions in `[0,1]`.

The report includes the matching historical metrics from
[DenseNet](../results/recorded/densenet_official_test.json) or
[DINO multichannel](../results/recorded/dinov3_official_test.json), plus
`difference_percentage_points = 100 * (new - historical)` for each metric.
Positive differences indicate higher new scores. These are descriptive
comparisons, not pass/fail thresholds. They are meaningful only with the same
original 24,188 test samples, correct labels, and class mapping. Matching numbers
do not certify the input source or model identity.

The evaluator implements the metrics locally; it does not invoke an external
benchmark server or certify an official submission. Keep test evaluation separate
from choosing members, stopping epochs, or fusion settings. The historical scores
are recorded results; this release has not been validated by a fresh full GPU rerun.
The evaluation command is checked with synthetic CPU fixtures, not a new real-data
accuracy measurement. See [RESULTS_AND_CODE.md](RESULTS_AND_CODE.md) for result scope.
