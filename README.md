# LCZ42: DenseNet and DINO multichannel ensembles

Code for **two separate ten-member ensembles**, using only the final selected models:

| Ensemble | Model | Input |
| --- | --- | --- |
| **DenseNet** | DenseNet201 trained from scratch | Nine channels: 3 Sentinel-1 + 6 Sentinel-2; three members use frozen SEN2SRLite preprocessing |
| **DINO multichannel** | SAT-493M DINOv3 ViT-L/16 with a trainable 9-to-3 adapter and 17-class head, all fine-tuned together | Nine channels: 3 Sentinel-1 + 6 Sentinel-2 |

Each ensemble averages its ten members' **softmax probabilities** with weight 0.1
per member. The two ensembles are reported separately, with no cross-family fusion.
Members, channel masks, seeds, stopping epochs, and normalization are supplied;
no candidate search or City-Dev reconstruction is required.

### Key implementation details

- **Normalization**: Channel-wise train-only z-scores (`(x - mean) / std`, no epsilon) fitted on the 274,400 City-Dev training rows and reused unchanged for full-data retraining.
- **DenseNet (9-channel DenseNet201)**: Trained from scratch with `AdamW` (`lr=1e-3`, cosine decay to `eta_min=1e-5`, `weight_decay=1e-4`), batch size `128`, `bfloat16` autocast, and gradient-norm clipping `5.0` over a 30-epoch horizon. For the non-SR policies (`spectral`, `cat_spectral`, `cat_no_rotation`), baseline paired geometry (random H/V flips and uniform 90° rotations) is applied first; `cat_spectral` and `cat_no_rotation` use a **single-image 2×2 self-mosaic** (`p=0.5`, four views of the same patch; no other samples or labels are drawn), and `cat_no_rotation` disables only the extra per-tile rotations inside the mosaic. The three `sr` members (`c07`, `c11`, `c15`) use frozen SEN2SRLite 64×64 optical inputs + bilinearly resized 64×64 SAR inputs with no data augmentation.
- **DINO multichannel (9-channel DINOv3 ViT-L/16)**: Fine-tuned with `AdamW` (`backbone lr=1e-5`, `head & adapter lr=1e-4`, `weight_decay=0.05`), effective batch size `64` (`8 × 8`), 6-epoch horizon (5% linear warmup `0.1× -> 1.0×`, cosine decay to `0.05×`), `bfloat16` autocast with a bias-free `float32`-guarded 1×1 adapter (`Conv2d(9, 3, kernel_size=1, bias=False)`, 27 weights), gradient-norm clipping `1.0`, and no data augmentation. Canonical 9-channel input order: slots `0–2` = the three shortest-wavelength selected S2 bands in descending wavelength order (`reversed(sorted(s2)[:3])`), reconstructed from z-scores without `[0, 1]` clamping, bilinearly resized to `128×128`, and normalized with SAT-493M statistics; slots `3–5` = 3 selected S1 SAR channels; slots `6–8` = remaining 3 S2 channels (train-z-scored and bilinearly resized to `128×128`).

## Get started

Use Python 3.11 and `uv` 0.9 or newer. Run all subsequent commands from the repository root:

```bash
git clone https://github.com/readlnh/lcz42-cross-city-experiments.git
cd lcz42-cross-city-experiments
uv sync --frozen --python 3.11
```

Obtain LCZ42 `training.h5` and `testing.h5` and your chosen family's external
assets. Follow [data paths and asset acquisition](docs/REPRODUCE.md#inputs-and-environment)
to set `LCZ_DATA_DIR` and the model paths used below.
Training and inference run locally on a CUDA GPU with native bfloat16 support and
sufficient VRAM for the fixed batch sizes. See the
[environment requirements](docs/REPRODUCE.md#local-environment-check).
The unified commands do not accept `--batch-size`; that option is available only
in the lower-level scripts described in the environment guide.

## Train and predict

```mermaid
flowchart TD
    inputs["Obtain LCZ42 data and the chosen family's external assets"]
    inputs --> train["Train: prepare inputs and train the ten final members"]
    train --> predict["Predict: run the ten members and average softmax probabilities"]
    predict --> output["One family output: 24,188 test rows × 17 LCZ classes"]
```

Choose one family, or run both independently. Each training command prepares its
run records and trains all ten members sequentially on all 352,366 training rows.
Each prediction command writes the ten member probability matrices and their mean.

**DenseNet** — requires SEN2SRLite source and weights:

```bash
uv run --frozen lcz-ensemble train --family densenet \
  --data-dir "$LCZ_DATA_DIR" \
  --sr-source-root "$LCZ_SR_SOURCE_ROOT" --sr-weights-root "$LCZ_SR_WEIGHTS_ROOT"

uv run --frozen lcz-ensemble predict --family densenet \
  --data-dir "$LCZ_DATA_DIR" \
  --sr-source-root "$LCZ_SR_SOURCE_ROOT" --sr-weights-root "$LCZ_SR_WEIGHTS_ROOT"
```

**DINO multichannel** — requires SAT-493M initialization; no SR cache:

```bash
uv run --frozen lcz-ensemble train --family dino_multichannel \
  --data-dir "$LCZ_DATA_DIR" --model-dir "$LCZ_DINO_MODEL_DIR"

uv run --frozen lcz-ensemble predict --family dino_multichannel \
  --data-dir "$LCZ_DATA_DIR" --model-dir "$LCZ_DINO_MODEL_DIR"
```

The default prediction directories are `outputs/densenet_predictions` and
`outputs/dino_multichannel_predictions`. Each contains `cXX_scores.mat` / `.txt` and
`ensemble_mean_scores.mat` / `.txt`. Rows follow `testing.h5` order; columns are
zero-based LCZ classes `0..16`. The predicted class is the largest mean probability.

Training starts a new run; add `--resume` to the same command to continue it.
Completed members are validated and skipped; saved members resume and untouched
members start normally. Prediction needs all ten completed members. Add
`--dry-run` to preview commands without running them. See
[REPRODUCE.md](docs/REPRODUCE.md) for run paths, interrupted runs, and optional CPU
fusion checks. No configuration editing or cluster infrastructure is needed.
`python -m lcz_ensemble` is equivalent to the installed `lcz-ensemble` command.

## Optional test-set evaluation

After prediction, read `label` directly from the same official `testing.h5` to
compute accuracy and macro-F1 on CPU and compare with the historical results.
No label conversion is needed. For example, for DINO:

```bash
uv run --frozen lcz-ensemble evaluate --family dino_multichannel \
  --scores outputs/dino_multichannel_predictions/ensemble_mean_scores.mat \
  --labels "$LCZ_DATA_DIR/testing.h5" \
  --output outputs/dino_multichannel_evaluation.json
```

For DenseNet, use `--family densenet` and its prediction path. See
[EVALUATION.md](docs/EVALUATION.md) for both commands, alignment checks, and
optional NPZ labels if your H5 has no `label` dataset. Data and labels remain
user-supplied; evaluation uploads nothing.
Historical scores are reference values, not guaranteed reproduction targets.

## City-Dev validation rows

The [City-Dev validation row list](configs/citydev/citydev_validation_rows_0based.txt)
identifies the **77,966 validation patches extracted from the original
352,366-row `training.h5`**. It has one ascending, zero-based `training.h5`
row index per line and no header. The remaining 274,400 rows form the
City-Dev training subset. This is our internal, geographically separated
validation split; it is **not** the dataset provider's `validation.h5` or
`testing.h5`. Preserve the original `training.h5` row order when applying the
list. MATLAB users should add 1 to each index before indexing an array.

The text file contains row numbers only, with no satellite images or labels.
It is an exact plain-text export of the `dev` indices in the
[frozen split record](configs/citydev/citydev_split.json). See
[CITY_DEV_SPLIT.md](docs/CITY_DEV_SPLIT.md) for the city groups and a local
reconstruction check. Final selected models are retrained on all 352,366
original training rows after City-Dev selection.

## Configuration and layout

Each ensemble has one complete configuration, including its ten members, channel
masks, epochs, training settings, and supplied normalization:

```text
configs/densenet.json
configs/dino_multichannel.json
configs/citydev/                  # optional split and geographic records
scripts/train/densenet.py
scripts/train/dino_multichannel.py
scripts/eval/densenet.py
scripts/eval/dino_multichannel.py
```

The CLI handles preparation and member loops. Runs are stored in
`outputs/densenet/cXX/` or `outputs/dino_multichannel/cXX/`, with `last.pt` for
resume and `final.pt` for inference. Generated run records are outputs, not
additional configurations to maintain. City-Dev reconstruction remains optional.

## Scope and supporting records

Data, external pretrained assets, the twenty trained member checkpoints, and
prediction arrays are **not bundled**. Inference requires checkpoints from a completed
training run, including its run records. Fresh training may differ from the recorded
scores. The simplified commands have engineering checks, but a fresh complete GPU
training/inference run has not been performed to validate this release.

- [METHODS.md](docs/METHODS.md): exact architectures, final members, and ensemble rule.
- [CODE_MAP.md](docs/CODE_MAP.md): implementation, internal stages, and output paths.
- [RESULTS_AND_CODE.md](docs/RESULTS_AND_CODE.md): recorded results and verification limits.
- [CITY_DEV_SPLIT.md](docs/CITY_DEV_SPLIT.md): optional split records and local reconstruction.

The final members and epochs were selected using the city-disjoint City-Dev partition
without tuning on official validation/test labels. Earlier exploration inspected
official test scores; the preceding statement concerns the final selection process.
Candidate-search experiments are excluded from this release.

Code and documentation use the [MIT License](LICENSE). Data and external weights
retain their providers' terms. We publish split records and reconstruction code,
without uploading LCZ42 data or the extracted validation set. See
[DATA_LICENSE.md](docs/DATA_LICENSE.md) for the differing mediaTUM v4.2 / Hugging Face
license declarations and optional local subset export.
