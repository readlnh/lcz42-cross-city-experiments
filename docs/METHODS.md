# DenseNet and DINO multichannel: final methods

This page defines the **two separate ten-member ensembles** in the [README](../README.md).
Use [REPRODUCE.md](REPRODUCE.md) to retrain either family directly from the
supplied final member configurations. [City-Dev split records](CITY_DEV_SPLIT.md)
are retained separately for reference.
Both families retrain on all 352,366 labelled `training.h5` rows using the
supplied City-Dev-train normalization and each member's selected stopping epoch.

## Terms used in this release

| Term | Meaning |
| --- | --- |
| DenseNet | The nine-channel DenseNet201 method, trained from scratch |
| DINO multichannel | The nine-channel SAT-493M DINOv3 ViT-L/16 method with a trainable adapter and class head |
| Member | One classifier with its own fixed channel mask, stopping epoch, and independently trained weights |
| Ensemble | The equal arithmetic mean of ten members' softmax probability vectors within one family |
| Member scores | The softmax probabilities in `cXX_scores.mat` / `.txt`; pre-softmax values are explicitly named raw logits |
| Frozen selection | The supplied member IDs, channel masks, and stopping epochs in each ensemble configuration |
| Run records | Generated files describing the recipe and inputs; DenseNet also records cache identity in `run.json`. Model weights are saved separately |
| City-Dev | The city-disjoint partition of `training.h5`: 274,400 training rows and 77,966 development rows |
| Full-data retraining | New training on all 352,366 `training.h5` rows to the frozen epochs: DenseNet starts from scratch and DINO multichannel starts from SAT-493M weights |

Final retraining does not continue from City-Dev checkpoints. The CLI and the two
complete configuration files consistently use `densenet` and `dino_multichannel`.
`DINOv3` in recorded result tables is the architecture label for DINO multichannel.
The `cXX` member IDs are preserved so outputs match the reported members.

## DenseNet ensemble

Each member is a nine-input-channel, 17-class DenseNet201 trained from scratch.
Seven selected members use native 32×32 inputs with the frozen `spectral`,
`cat_spectral`, or `cat_no_rotation` policy implemented in
[`augmentation.py`](../lcz_ensemble/augmentation.py). The three `sr` members
(`c07`, `c11`, `c15`) use cached SEN2SRLite optical inputs at 64×64 and bilinearly
resized SAR inputs at the same size. This SR branch is implemented in
[`sr_dataset.py`](../lcz_ensemble/sr_dataset.py),
[`sen2sr_lite_loader.py`](../lcz_ensemble/sen2sr_lite_loader.py), and the
[final trainer](../scripts/train/densenet.py).
SEN2SRLite remains frozen preprocessing within DenseNet; each classifier is
trained independently from scratch. The `citydev` dataset/cache names are
retained in code, but the final recipe processes all training rows.

## DINO multichannel ensemble

“DINO multichannel” here means **DINOv3 ViT-L/16 initialized from SAT-493M**,
with a trainable float32 1×1 nine-to-three-channel adapter and a 17-class head.
The backbone, adapter, and head are fine-tuned together. Inputs are resized to
128×128. The adapter is initialized to pass through the optical anchor channels,
with zero weights on the other selected inputs. The selected masks
specify channel membership; the adapter's anchor-first channel order is defined
in [`dinov3_input_spec.py`](../lcz_ensemble/dinov3_input_spec.py)
and [`dino_multichannel.py`](../lcz_ensemble/dino_multichannel.py).
Augmentation-policy labels in the DenseNet configuration do not prescribe DINO preprocessing.

DINO's ten selected masks are defined in
[`configs/dino_multichannel.json`](../configs/dino_multichannel.json).
The run's `inputs.json` is generated automatically from it. DINO does not require
DenseNet training, DenseNet predictions, or the SEN2SRLite cache.

## Frozen optimization recipe

| Setting | DenseNet | DINO multichannel |
| --- | --- | --- |
| Optimizer | AdamW | AdamW |
| Learning rate | 0.001 | Backbone: 1e-5; head and adapter: 1e-4 |
| Weight decay | 0.0001 | 0.05 |
| Batch size | 128 | 8, with gradient accumulation 8 |
| Learning-rate horizon | 30 epochs, cosine decay | 6 epochs, warmup over the first 5% of total optimizer steps, then cosine decay |
| Stopping point | Frozen epoch for each member | Frozen epoch for each member |

The scheduler retains its full 30-epoch or six-epoch horizon even when a member
stops earlier. A DINO member selected at epoch 1 still follows the first epoch
of the six-epoch schedule. No new development-set selection or normalization
fitting takes place during final full-data retraining.
The implementations are the [DenseNet final trainer](../scripts/train/densenet.py)
and [DINO final trainer](../scripts/train/dino_multichannel.py).

## Frozen members

Indices `0..7` refer to Sentinel-1 and `8..17` to Sentinel-2 in the concatenated
18-channel source; each classifier receives the selected nine channels.
Every mask selects 3 S1 and 6 S2 channels. The table contains the union of the
two families' selected IDs. Read each family's epoch column separately: its
ten non-dash entries define that family's ensemble; a dash means the member ID
is not used by that family. These rows are transcribed from
[`densenet.json`](../configs/densenet.json) and
[`dino_multichannel.json`](../configs/dino_multichannel.json), the authoritative
machine-readable configurations. The epochs are full-data retraining lengths,
selected using City-Dev standalone macro-F1.

| ID | Channels (zero-based) | DenseNet policy | DenseNet epochs | DINO multichannel epochs |
| --- | --- | --- | ---: | ---: |
| c00 | 0, 3, 4, 8, 9, 10, 11, 12, 13 | — | — | 3 |
| c01 | 4, 5, 6, 9, 11, 12, 13, 14, 17 | spectral | 2 | 1 |
| c02 | 0, 2, 3, 8, 9, 11, 12, 16, 17 | cat_spectral | 10 | — |
| c04 | 0, 3, 5, 9, 10, 13, 14, 15, 17 | cat_no_rotation | 23 | 1 |
| c05 | 0, 5, 7, 9, 10, 11, 12, 13, 17 | spectral | 2 | — |
| c07 | 1, 4, 5, 8, 9, 11, 14, 15, 17 | sr | 23 | 2 |
| c09 | 0, 1, 5, 9, 10, 11, 12, 13, 15 | spectral | 3 | 3 |
| c10 | 0, 1, 5, 8, 9, 10, 11, 12, 16 | — | — | 3 |
| c11 | 2, 3, 4, 8, 9, 10, 12, 15, 16 | sr | 23 | 5 |
| c12 | 0, 4, 7, 8, 9, 11, 13, 14, 16 | — | — | 3 |
| c13 | 1, 3, 6, 9, 10, 11, 13, 15, 16 | spectral | 29 | 4 |
| c14 | 3, 6, 7, 10, 11, 12, 13, 14, 15 | cat_spectral | 10 | — |
| c15 | 0, 1, 5, 9, 10, 11, 14, 15, 16 | sr | 20 | 4 |

The supplied ten-member sets were selected independently from the same
16-mask pool. Final reproduction uses these sets directly. Within a family,
each member has its own channel mask and trained weights; member IDs identify
configurations, rather than random-seed averages.

## Ensemble construction

For each family F and input x:

```text
p_m(x) = softmax(logits_m(x))
P_F(x) = sum(p_m(x) for m in the ten selected members of F) / 10
predicted_class_F(x) = argmax(P_F(x))
```

All members have weight 0.1. Average the **probabilities**, maintaining the
same row and class order. Each family produces its own 24,188 × 17 matrix;
rows follow `testing.h5` order, and columns correspond to zero-based LCZ IDs
`0..16`. DenseNet and DINO multichannel outputs are reported separately.
A cross-family combination is outside the reported reproduction recipe.

Each exporter writes per-member `cXX_scores.mat` / `.txt` probabilities and
`ensemble_mean_scores.mat` / `.txt`. DenseNet also exports member raw logits;
DINO exports probabilities only. Apply softmax once to member logits; use
exported probability files directly in the mean.

The [family-specific CPU checks](REPRODUCE.md#recompute-and-check-each-ensemble)
recompute the mean and compare it with the exporter's output. This checks fusion
consistency. The optional [test-set evaluation](EVALUATION.md) uses user-supplied
labels to compute accuracy and macro-F1. Predicted classes are probability argmax;
macro-F1 averages all 17 classes with zero F1 for undefined classes
(`zero_division=0`). Evaluation does not change members, epochs, or fusion.

Training and inference run locally on a CUDA GPU with native bfloat16 support
and sufficient VRAM for the frozen batches. CPU handles record verification
and probability fusion; see [environment setup](REPRODUCE.md#local-environment-check).

Use [REPRODUCE.md](REPRODUCE.md) for asset acquisition, local input paths,
training, export, and the independent mean checks. Use
[CITY_DEV_SPLIT.md](CITY_DEV_SPLIT.md) for the retained split records and reconstruction
script. Member-search experiments are not included in this release.
