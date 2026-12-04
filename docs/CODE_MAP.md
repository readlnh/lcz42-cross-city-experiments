# Code map for the final ensembles

Start with [README.md](../README.md) and follow [REPRODUCE.md](REPRODUCE.md).
The release trains and predicts exactly ten final DenseNet members and ten final
DINO multichannel members. Member search and other experiments are excluded.

## Entry points and configuration

`lcz-ensemble train` and `lcz-ensemble predict` accept `--family densenet` or
`--family dino_multichannel`. The same training command with `--resume` continues
an ensemble; `--member-id cXX` restricts training to one final member.
[`cli.py`](../lcz_ensemble/cli.py) handles command order, and
[`run_state.py`](../lcz_ensemble/run_state.py) handles resume decisions.
`lcz-ensemble evaluate` optionally computes test metrics on CPU using user-supplied
labels directly from official `testing.h5` (`label`), or optional indexed NPZ;
see [EVALUATION.md](EVALUATION.md).
`python -m lcz_ensemble` is equivalent. Train/predict `--dry-run` previews commands only.

Each family has one authoritative configuration:

- [`configs/densenet.json`](../configs/densenet.json)
- [`configs/dino_multichannel.json`](../configs/dino_multichannel.json)

Each includes all ten members, channels, epochs, training settings, normalization,
full-training scope, and recorded City-Dev metrics.
[`config.py`](../lcz_ensemble/config.py) validates these recipes and derives run
records. The generated `ensemble.json` snapshot, `members.json`, `normalization.json`,
and `training_rows.json` are machine outputs. DenseNet additionally records its
input/cache identities in `run.json` and `sr_training_cache.json`; DINO derives
`recipe.json` and `inputs.json` for its trainer. Users do not edit these records.

## Underlying stages

| Stage | DenseNet | DINO multichannel |
| --- | --- | --- |
| Prepare training inputs | `scripts.data.cache_sr_training` | No SR cache |
| Prepare run records | `scripts.data.prepare_run --family densenet` | `scripts.data.prepare_run --family dino_multichannel` |
| Train one final member | `scripts.train.densenet` | `scripts.train.dino_multichannel` |
| Prepare test inputs | `scripts.data.cache_sr_test` | No SR cache |
| Predict and export the mean | `scripts.eval.densenet` | `scripts.eval.dino_multichannel` |
| Optional independent CPU fusion | `scripts.eval.ensemble_scores --family densenet` | `scripts.eval.ensemble_scores --family dino_multichannel` |

The CLI calls these stages internally. Train/cache/predict parameters retain the
published method. The training cache covers every `training.h5` row.
The installed `lcz-ensemble-scores` command invokes `scripts.eval.ensemble_scores`.
`scripts.eval.evaluate` implements the optional evaluation command and can also be
called with `python -m scripts.eval.evaluate`. It uses `lcz_ensemble.metrics` for
fixed-17-class metrics and `results/recorded/` only for historical comparison.
The public train/predict CLI does not accept `--batch-size`. For GPU inference/cache
batch adjustment, use the lower-level DINO prediction or SR cache scripts listed
above; see the [environment guide](REPRODUCE.md#local-environment-check).

## Model implementation

- `lcz_ensemble.models`: nine-channel DenseNet201 initialized from scratch.
- `lcz_ensemble.augmentation`, `lcz_ensemble.nine_channel`: DenseNet augmentation and masks.
- `lcz_ensemble.sen2sr_lite_loader`, `lcz_ensemble.sr_input`, `lcz_ensemble.sr_dataset`:
  frozen SR preprocessing for three DenseNet members.
- `lcz_ensemble.dinov3_input_spec`, `lcz_ensemble.dinov3_preprocessing`,
  `lcz_ensemble.dino_multichannel`: DINO masks, SAT normalization, adapter, and classifier.
- `lcz_ensemble.dataset`, `lcz_ensemble.paired`, `lcz_ensemble.training`: sensor reading,
  normalization, deterministic loading, and checkpoint/RNG state.
- `lcz_ensemble.validation`, `lcz_ensemble.records`, `lcz_ensemble.densenet_run`:
  input, run, cache, and checkpoint consistency.

## Default output locations

| Artifact | DenseNet | DINO multichannel |
| --- | --- | --- |
| Training SR cache and sidecar | `outputs/densenet_sr_training_cache.h5` / `.json` | Not used |
| Run directory | `outputs/densenet/` | `outputs/dino_multichannel/` |
| Final checkpoint | `outputs/densenet/cXX/final.pt` | `outputs/dino_multichannel/cXX/final.pt` |
| Resume checkpoint | `outputs/densenet/cXX/last.pt` | `outputs/dino_multichannel/cXX/last.pt` |
| Member config, history, completion record | Beside each checkpoint | Same |
| Test SR cache and sidecar | `outputs/densenet_predictions_sr_cache.h5` / `.json` | Not used |
| Prediction directory | `outputs/densenet_predictions/` | `outputs/dino_multichannel_predictions/` |
| Member probabilities | `cXX_scores.mat` / `.txt` | Same |
| Family mean | `ensemble_mean_scores.mat` / `.txt` | Same |

Prediction means have 24,188 rows in `testing.h5` order and 17 columns for classes
`0..16`. DenseNet also exports member raw logits. Use `--run-dir` and prediction
`--output-dir` to choose other paths. See [resume rules](REPRODUCE.md#resume-an-interrupted-member).

## Optional records

[`configs/citydev/`](../configs/citydev/) and
[City-Dev reconstruction](CITY_DEV_SPLIT.md) are retained independently.
`scripts.data.recreate_citydev_split` reconstructs the fixed partition without
member search. `lcz_ensemble.protocol` contains the row-record helpers.

`scripts.verify.verify_recorded_results` checks only the two final evaluation records;
`scripts.verify.make_final_table` renders their comparison with recorded City-Dev
metrics. Both are CPU metadata checks, not new model evaluations. See
[RESULTS_AND_CODE.md](RESULTS_AND_CODE.md).
