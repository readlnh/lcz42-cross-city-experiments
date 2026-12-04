# Reproduce DenseNet and DINO multichannel ensembles

This is the main recipe for the **two reported, separate ten-member ensembles**:
nine-channel DenseNet201 and DINO multichannel (SAT-493M DINOv3 ViT-L/16). [The exact
members and architecture details](METHODS.md) are frozen in
[`densenet.json`](../configs/densenet.json) and
[`dino_multichannel.json`](../configs/dino_multichannel.json).

## Run order

1. Install the locked environment from the repository root, as described below.
2. Set your local input paths and obtain only the assets needed by your chosen family.
3. Run the independent [DenseNet](#densenet-full-data-retraining) or
   [DINO multichannel](#dino-multichannel-full-data-retraining) recipe, or both. DINO does
   not require DenseNet training or its SR cache.
4. Optionally [recompute and compare](#recompute-and-check-each-ensemble) the
   probability mean for each family you ran. Prediction already includes fusion.
5. Optionally [evaluate test-set metrics](#optional-test-set-evaluation) with your own
   row-aligned labels and compare with the historical results.

The supplied ten-member configurations and normalization define the reported recipe;
see [release terminology](METHODS.md#terms-used-in-this-release). The
[City-Dev split records](CITY_DEV_SPLIT.md) are retained for reference and do not
need to be reconstructed for final training. Candidate search is not part of this release.

Use Python 3.11 and `uv` 0.9 or newer. If you have not cloned the repository, start with
the [README setup](../README.md#get-started). Run all commands below from the
**repository root in the same Bash session**:

```bash
set -euo pipefail
uv sync --frozen --python 3.11
```

All paths under `configs/` and `outputs/` are relative to that root. The public
`lcz-ensemble` command prepares the run and trains all ten fixed members sequentially.
Choose your family below; no member loop or configuration editing is needed.
Training requires a new run directory. Prediction requires that family's completed
run and a new output directory. Commands stop immediately if a stage fails.
Use `--dry-run` to print the underlying commands without reading data or running them.
See [resuming a member](#resume-an-interrupted-member) if training is interrupted.

## Local environment check

```bash
uv run --frozen python -m lcz_ensemble.runtime
# Before training or model inference:
uv run --frozen python -m lcz_ensemble.runtime --require-bfloat16
```

The locked environment uses PyTorch 2.7.1 and torchvision 0.22.1. GPU stages need a
CUDA-enabled PyTorch build and a compatible local NVIDIA driver; the second check above
must pass before starting GPU work. A successful CPU installation alone does not
establish GPU readiness.

The first command also works on a CPU-only machine. The second checks CUDA and native
bfloat16 support (compute capability 8.0 or newer) and fails with an actionable message
if unavailable. Skip it for CPU-only record verification or fusion. SEN2SRLite cache
construction requires CUDA but does not require bfloat16.
If needed, run `export CUDA_VISIBLE_DEVICES=0` in the same shell before GPU
commands to choose a local device.
The command uses the first visible device; it does not contact a scheduler. GPU entry
points set `CUBLAS_WORKSPACE_CONFIG=:4096:8` when unset so deterministic CUDA operations
do not rely on environment variables from an old job script.

Training keeps the published batch sizes and optimization horizon. If your GPU runs out
of memory, use a device with more VRAM for the frozen recipe. Changing training batch
sizes defines a new experiment. The unified `lcz-ensemble train` and
`lcz-ensemble predict` commands do **not** accept `--batch-size`.
For smaller inference/cache batches, that option is available only in the lower-level
[DINO prediction script](../scripts/eval/dino_multichannel.py) and the SR
[training-cache](../scripts/data/cache_sr_training.py) /
[test-cache](../scripts/data/cache_sr_test.py) scripts. This does not change training
batch sizes. The recorded runs used A40 GPUs. Other GPU models are
accepted based on their capabilities, but need enough memory for the fixed training
recipe. GPU timings and bitwise-identical weights are not guaranteed across hardware.
This public release has not been validated by a fresh full GPU rerun on another GPU model.

Run records associate each member with its recipe, data, normalization, and model
assets. Resume checks compare these inputs and training settings; source formatting,
file locations, modification times, and GPU names are not identity requirements.
Changes to the training method should start a new run.

## Inputs and environment

The complete training file contains 352,366 labelled rows; final inference uses 24,188
test inputs. Neither family needs `validation.h5` for this recipe. The City-Dev
normalization is already supplied; do not refit it or rerun the city split to reproduce
the final ensembles.

| Asset | DenseNet branch | DINO multichannel branch |
| --- | --- | --- |
| Original LCZ42 `training.h5` and `testing.h5` | Required | Required |
| Original `training_geo.h5` | Only needed for optional City-Dev reconstruction | Same |
| SEN2SRLite source and six weight files | Required for three selected members | Not used |
| SAT-493M DINOv3 ViT-L/16 `config.json` and `model.safetensors` | Not used | Required |

Obtain the original LCZ42 files from the [dataset
maintainers](https://github.com/zhu-xlab/So2Sat-LCZ42) and the applicable external
models from the table below. Data and weights are not downloaded by the example
commands.

Set the paths for your chosen family to the locations where you placed these assets. The
`$HOME` paths below are editable local examples, not required locations or directories
created by this guide:

```bash
export LCZ_DATA_DIR="$HOME/datasets/LCZ42"
# DINO multichannel only:
export LCZ_DINO_MODEL_DIR="$HOME/models/dinov3-vitl16-pretrain-sat493m"
# DenseNet only; source checkout and downloaded weights may be separate:
export LCZ_SR_SOURCE_ROOT="$HOME/models/SEN2SR"
export LCZ_SR_WEIGHTS_ROOT="$HOME/models/SEN2SRLite"
```

Expected layout:

```text
$LCZ_DATA_DIR/training.h5
$LCZ_DATA_DIR/training_geo.h5      # optional City-Dev reconstruction only
$LCZ_DATA_DIR/testing.h5
$LCZ_DINO_MODEL_DIR/config.json
$LCZ_DINO_MODEL_DIR/model.safetensors
$LCZ_SR_SOURCE_ROOT/              # five source paths listed below
$LCZ_SR_WEIGHTS_ROOT/             # six weight filenames listed below
```

DINO's ten selected channel masks are specified in
[`configs/dino_multichannel.json`](../configs/dino_multichannel.json).
Run preparation automatically generates `inputs.json` from that configuration;
users do not obtain or edit it separately. DINO is independent of the DenseNet
configuration and SR cache.

LCZ42 data are obtained separately from the provider. The mediaTUM v4.2 page
states CC BY-SA 4.0, while the publisher's Hugging Face card states CC BY 4.0;
see [DATA_LICENSE.md](DATA_LICENSE.md) for the source-specific notices.
This repository provides split records and reconstruction code without hosting
the source data or extracted validation set. The code remains MIT-licensed.

### External model acquisition

| Asset | Provider and exact variant | Access and use conditions |
| --- | --- | --- |
| DINOv3 initialization | [Meta's `facebook/dinov3-vitl16-pretrain-sat493m`](https://huggingface.co/facebook/dinov3-vitl16-pretrain-sat493m). Obtain its `config.json` and `model.safetensors` together in `--model-dir`. | The Hugging Face page requires sign-in and agreement to share account information before access. Review and accept the [DINOv3 license](https://ai.meta.com/resources/models-and-libraries/dinov3-license/) yourself. Acknowledge DINOv3 in publications and follow its terms for any redistribution. |
| SEN2SRLite preprocessing | [ESA OpenSR source](https://github.com/ESAOpenSR/SEN2SR) and the [SEN2SRLite `main` model files](https://huggingface.co/tacofoundation/SEN2SR/tree/main/SEN2SRLite/main), including all six `*.safetensor` files named in [`sen2sr_lite_loader.py`](../lcz_ensemble/sen2sr_lite_loader.py). | Both linked repositories are public and currently identify their material as CC0-1.0. Check the provider pages for current terms. Use the documented model variant and compatible source files; the loader loads the model states without a historical hash whitelist. |

The provider weights are **external initial assets**. DenseNet201 is trained from
scratch; the ten final DenseNet and ten final DINOv3 fine-tuned member checkpoints are
outputs of this study and are not included in this Git repository. Do not redistribute
provider weights as part of a source release without checking their terms. The
SEN2SRLite `--source-root` must contain the five source paths, and `--weights-root` must
contain the six weight filenames, specified in
[`sen2sr_lite_loader.py`](../lcz_ensemble/sen2sr_lite_loader.py):

```text
$LCZ_SR_SOURCE_ROOT/
  models/opensr_baseline/cnn.py
  models/tricks.py
  nonreference.py
  referencex2.py
  referencex4.py
$LCZ_SR_WEIGHTS_ROOT/
  sr_model.safetensor
  sr_hard_constraint.safetensor
  f2_model.safetensor
  f2_hard_constraint.safetensor
  model.safetensor
  hard_constraint.safetensor
```

Place the six weight files directly in the weights root, without a nested model folder.
Use the same source and weight roots for training and test cache creation.

Use the documented dataset and model variants for the reported recipe. The scripts
check data dimensions, labels, normalization, model configuration, and completed runs.
Content fingerprints in run records identify the inputs actually used, so resume and
SR cache reuse cannot silently mix different data or weights. Moving files or touching
their timestamps does not invalidate a run. Archived hashes remain provenance only.

<a id="densenet201-full-data-retraining"></a>

## DenseNet full-data retraining

Train the final ten-member DenseNet ensemble:

```bash
uv run --frozen lcz-ensemble train --family densenet \
  --data-dir "$LCZ_DATA_DIR" \
  --sr-source-root "$LCZ_SR_SOURCE_ROOT" --sr-weights-root "$LCZ_SR_WEIGHTS_ROOT"
```

This builds the full training SR cache, prepares the fixed run records, and trains
ten DenseNet201 members from scratch on all 352,366 training rows to their supplied
epochs. SEN2SRLite is preprocessing for `c07`, `c11`, and `c15`, not a third ensemble.
The default run directory is `outputs/densenet`; its training cache is
`outputs/densenet_sr_training_cache.h5` with a `.json` sidecar.
Each member checkpoint is `outputs/densenet/cXX/final.pt`.

Run inference after all ten members finish:

```bash
uv run --frozen lcz-ensemble predict --family densenet \
  --data-dir "$LCZ_DATA_DIR" \
  --sr-source-root "$LCZ_SR_SOURCE_ROOT" --sr-weights-root "$LCZ_SR_WEIGHTS_ROOT"
```

This builds the test SR cache at `outputs/densenet_predictions_sr_cache.h5` and
exports member probabilities and their equal mean to `outputs/densenet_predictions`.
Use the same SR source and weights as training.

<a id="dinov3-full-data-retraining"></a>

## DINO multichannel full-data retraining

Train the final ten-member DINO ensemble:

```bash
uv run --frozen lcz-ensemble train --family dino_multichannel \
  --data-dir "$LCZ_DATA_DIR" --model-dir "$LCZ_DINO_MODEL_DIR"
```

This prepares the fixed run records and fine-tunes all ten nine-channel DINOv3
members on all 352,366 training rows to their supplied epochs. It uses no DenseNet
or SR cache. The default run directory is `outputs/dino_multichannel`; each member checkpoint
is `outputs/dino_multichannel/cXX/final.pt`. All adapter, backbone, and classifier
parameters are trained using the existing recipe.

Run inference after all ten members finish:

```bash
uv run --frozen lcz-ensemble predict --family dino_multichannel \
  --data-dir "$LCZ_DATA_DIR" --model-dir "$LCZ_DINO_MODEL_DIR"
```

This exports member probabilities and their equal mean to `outputs/dino_multichannel_predictions`.
The model directory must contain SAT-493M ViT-L/16 `model.safetensors` and matching
`config.json`, the same initialization used for training.

### Paths and outputs

Both families support `--run-dir` for a different run location; pass that same path
to training and prediction. Prediction accepts `--output-dir` for a new prediction
directory. DenseNet caches are siblings of those directories, named
`<run-dir-name>_sr_training_cache.h5` and `<output-dir-name>_sr_cache.h5`.
The existing cache builder checks content identity before reusing or continuing a
cache; do not share a cache path between simultaneous runs.

Each prediction command already produces `ensemble_mean_scores.mat` / `.txt` by
averaging the ten members' softmax probabilities. No separate fusion command is
required. See the optional check below for independent verification.
The two ensembles remain separate; no cross-family fusion is performed.

## Resume an interrupted member

Use the **same training command with `--resume`** and the same input paths and
`--run-dir`. This continues the whole ensemble: completed members are validated
and skipped, members with `last.pt` resume with optimizer/scheduler/RNG state,
and members that never started are trained normally. Preparation is not repeated.

```bash
uv run --frozen lcz-ensemble train --family densenet \
  --data-dir "$LCZ_DATA_DIR" \
  --sr-source-root "$LCZ_SR_SOURCE_ROOT" --sr-weights-root "$LCZ_SR_WEIGHTS_ROOT" \
  --resume

uv run --frozen lcz-ensemble train --family dino_multichannel \
  --data-dir "$LCZ_DATA_DIR" --model-dir "$LCZ_DINO_MODEL_DIR" --resume
```

Run only your chosen family's command. Add `--member-id cXX` to train or resume
one selected member. A first training command may also use `--member-id` to prepare
a run and train just that member; later use `--resume` to finish the ensemble.
The run snapshot and derived records must match the published configuration;
input-content and checkpoint checks remain in place. Do not edit recipes during a run.

If a failed member has neither a valid completion record nor a resumable
`last.pt` and `config.json`, the command stops instead of overwriting it. Preserve
that member directory by moving it outside the run, then rerun with `--resume`
to start that member again. If interruption occurred during the final checkpoint
or completion-record write, preserve the affected member directory and restart it
this way rather than trying to treat a partial completion as finished.

If preparation failed before creating the run directory, rerun without `--resume`;
the SR builder can continue a matching incomplete cache. For incomplete run records,
preserve the directory and start with a new `--run-dir`. The unified layout applies
to newly prepared runs; it does not automatically migrate checkpoints from an older
run layout. Keep such runs with the code version that created them.

`--resume --dry-run` reads run records and previews decisions without reading sensor
or weight files. Its skipped members are not validated until an actual resume.

## Optional test-set evaluation

After prediction, `lcz-ensemble evaluate` computes accuracy and fixed-17-class
macro-F1 on CPU and compares with the matching historical result. Use the ensemble
**MAT** mean and the **same official `testing.h5`** used for prediction. The command
reads its `label` dataset directly, without label conversion or reading sensor arrays.
No GPU or model checkpoints are needed for evaluation.

Run only the command for your chosen family:

```bash
uv run --frozen lcz-ensemble evaluate --family densenet \
  --scores outputs/densenet_predictions/ensemble_mean_scores.mat \
  --labels "$LCZ_DATA_DIR/testing.h5" --output outputs/densenet_evaluation.json

uv run --frozen lcz-ensemble evaluate --family dino_multichannel \
  --scores outputs/dino_multichannel_predictions/ensemble_mean_scores.mat \
  --labels "$LCZ_DATA_DIR/testing.h5" --output outputs/dino_multichannel_evaluation.json
```

Prediction row/class IDs and label count/encoding are checked. H5 labels follow the
official file's sample order and LCZ class order; those assumptions cannot detect a
previously shuffled or mislabeled copy. H5 row/class ID datasets are checked when
present. If the H5 has no `label`, supply a row/class-indexed **NPZ** instead. See
[EVALUATION.md](EVALUATION.md) for supported layouts, optional NPZ, and alignment limits.

The report contains aggregate metrics, historical values, and differences in
percentage points. Existing reports are not overwritten. Use a new `--output`
path on reruns, or omit it to print only. This evaluates the supplied files; it
does not certify the label source, verify the predictions' model family, or
require a new run to equal the historical scores. Keep evaluation separate from
member/epoch selection. No labels or per-sample predictions are written to the report.

## Recompute and check each ensemble

Both exporters write `cXX_scores.mat`, `cXX_scores.txt`, and `ensemble_mean_scores.mat`
/ `.txt` in the corresponding prediction directory. DenseNet additionally writes member
raw logits; DINO exports probabilities only. Each family output has **24,188 rows × 17
classes**, in `testing.h5` row order and zero-based class order `0..16`.

This is an **optional** independent check, not a prerequisite for prediction.
Run **only the subsection(s) for the family outputs you generated**. Each block
independently recomputes the ten-member mean on CPU and checks it against its exporter's
`ensemble_mean_scores.mat`. Use a new recomputation prefix on reruns; the score command
will not overwrite existing MAT/TXT/JSON files.

### DenseNet probability-mean check

```bash
uv run --frozen lcz-ensemble-scores --family densenet \
  --scores-dir outputs/densenet_predictions \
  --output-prefix outputs/recomputed/densenet
uv run --frozen python - <<'PY_CHECK'
import numpy as np
from scipy.io import loadmat

exported = loadmat("outputs/densenet_predictions/ensemble_mean_scores.mat")["scores"]
recomputed = loadmat("outputs/recomputed/densenet.mat")["scores"]
np.testing.assert_allclose(exported, recomputed, rtol=0, atol=1e-6)
print("DenseNet: ten-member mean matches exporter")
PY_CHECK
```

### DINO multichannel probability-mean check

```bash
uv run --frozen lcz-ensemble-scores --family dino_multichannel \
  --scores-dir outputs/dino_multichannel_predictions \
  --output-prefix outputs/recomputed/dino_multichannel
uv run --frozen python - <<'PY_CHECK'
import numpy as np
from scipy.io import loadmat

exported = loadmat("outputs/dino_multichannel_predictions/ensemble_mean_scores.mat")["scores"]
recomputed = loadmat("outputs/recomputed/dino_multichannel.mat")["scores"]
np.testing.assert_allclose(exported, recomputed, rtol=0, atol=1e-6)
print("DINO multichannel: ten-member mean matches exporter")
PY_CHECK
```

The tolerance allows for the exporters' float32 ensemble output and the recomputation's
float64 accumulation. Predict a class by taking `argmax` over the 17 probabilities in
each row. Apply softmax to each model's logits before averaging; averaging logits or
class IDs defines a different ensemble. The two family outputs remain separate
throughout this recipe. A matching probability mean confirms fusion consistency; it does
not measure classification accuracy. The optional [test-set evaluator](EVALUATION.md)
computes metrics with user-supplied labels; those labels are not bundled.

## Scores, run records, and limitations

Each exporter reads the 24,188 unlabeled test rows in input order and emits 17-column
probabilities. It validates finite scores and probability sums. With individual
`cXX_scores.mat` or `.txt` files, the portable `lcz-ensemble-scores` command recomputes
either family's ten-model arithmetic mean. Its JSON sidecar records all input and output
hashes. Compare the results to the exporter's ensemble if independently checking fusion.
Optional label-based evaluation is documented in [EVALUATION.md](EVALUATION.md).

The public records omit internal source and checkpoint locations. They do not
contain image data, model weights, or a guarantee that future software versions will
reproduce the published scores bit for bit. The complete ten-model configuration has
high training and inference cost. The code and accompanying documentation are licensed
under [MIT](../LICENSE). External datasets and pretrained weights retain their providers'
terms; the repository license does not replace those terms.
