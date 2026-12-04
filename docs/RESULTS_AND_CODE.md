# Results and evidence for the two final ensembles

The main release provides code for **two separate ten-member ensembles**:
DenseNet201 and DINO multichannel (DINOv3 SAT-493M ViT-L/16). Both use nine-channel
inputs and equal means of member softmax probabilities. Follow the frozen
[main reproduction recipe](REPRODUCE.md#run-order). The
[City-Dev split records](CITY_DEV_SPLIT.md) are retained separately for reference.

## What can be reproduced or checked

| Task | Available code or evidence | Required inputs and boundary |
| --- | --- | --- |
| Verify the recorded results and render their comparison | Bundled final-ensemble records linked below and verification/table commands | No dataset or GPU needed. Verifies recorded evidence; does not independently recompute accuracy. |
| Retrain either reported final ensemble and export predictions | [DenseNet recipe](REPRODUCE.md#densenet-full-data-retraining), [DINO multichannel recipe](REPRODUCE.md#dino-multichannel-full-data-retraining), and the [DenseNet configuration](../configs/densenet.json) / [DINO configuration](../configs/dino_multichannel.json) | Requires original LCZ42 inputs, that family's external assets, and a compatible CUDA GPU. Uses the supplied member masks and stopping epochs. |
| Recompute each family's probability mean and compare with its exporter | [Independent CPU checks](REPRODUCE.md#recompute-and-check-each-ensemble) | Requires all ten selected member probability matrices, obtained by running the exporter or supplied separately. The arrays are not bundled. Agreement checks fusion consistency, not classification accuracy. |
| Compute test accuracy and macro-F1 from new predictions and compare with recorded results | [Optional CPU evaluator](EVALUATION.md), `lcz-ensemble evaluate` | Requires a family mean MAT and the same official `testing.h5` containing `label`, or optional indexed NPZ labels. Checks prediction IDs and label count/encoding; official H5 sample/class order is assumed. Data, labels, and predictions are not bundled. Historical agreement does not certify input provenance. |

The data, external pretrained assets, twenty final trained checkpoints, and
per-sample prediction arrays are not stored in this repository. Acquisition
links, documented asset variants, input checks, and local input variables are
in [REPRODUCE.md](REPRODUCE.md#inputs-and-environment).
Fresh stochastic training and different supported hardware may change scores;
the code specifies the reported protocol, without guaranteeing bitwise-identical
weights, predictions, or timing. This source release has not been validated by
a fresh full GPU rerun on another GPU model.

## Recorded sources for the final methods

| Evidence | Source | Interpretation |
| --- | --- | --- |
| Member IDs, nine-channel masks, selected epochs, and City-Dev metrics | [DenseNet configuration](../configs/densenet.json) and [DINO configuration](../configs/dino_multichannel.json) | Decisions and metrics from the reported City-Dev process, used directly by the final recipe |
| DenseNet descriptive official-test results | [densenet_official_test.json](../results/recorded/densenet_official_test.json) | Archived metrics for the original ten-member DenseNet predictions |
| DINO multichannel descriptive official-test results | [dinov3_official_test.json](../results/recorded/dinov3_official_test.json) | Archived metrics for the original ten-member DINO predictions |

The public recipe records omit internal locations while preserving member settings
and reported metrics. Identifiers in recorded evaluations refer to the original runs,
not checksums of the sanitized recipe files.

Each original official evaluation covers 24,188 test rows and 17 classes,
after the corresponding members, stopping epochs, and fusion rule were frozen.
The two ensembles are reported separately. Neither the recorded table nor the
main recipe adds a DenseNet-plus-DINO fusion result. These statements describe
the documented final selection process; earlier project exploration did inspect
official test scores, as explained in the [README](../README.md#scope-and-supporting-records).

## Check bundled records on CPU

After the [README setup](../README.md#get-started), run from the repository root:

```bash
uv run --frozen python -m scripts.verify.verify_recorded_results
uv run --frozen python -m scripts.verify.make_final_table
```

The [verifier](../scripts/verify/verify_recorded_results.py) checks the bundled
two final evaluation records, including agreement of available member lists with
the fixed recipes, sample counts, protocol flags, and label identities. These are consistency checks
on stored metadata and numbers, not an independent evaluation of model outputs
or label correctness.

The [table command](../scripts/verify/make_final_table.py) invokes that verifier
and renders only the final DenseNet201 and DINOv3 comparison. Its `DINOv3` row
means the nine-channel DINO multichannel ensemble defined in [METHODS.md](METHODS.md).
It reads City-Dev metrics from the `recorded_citydev` fields in
[`configs/densenet.json`](../configs/densenet.json) and
[`configs/dino_multichannel.json`](../configs/dino_multichannel.json), and official-test
metrics from the archived JSON files; it performs no training or inference. A successful
record check does not establish that a new GPU run has reproduced those scores.

## Release scope

This release documents only the two final ensembles. City-Dev split records and a
reconstruction script are retained separately; candidate-search experiments are excluded. The supported reproduction path is full-data retraining,
test prediction export (including the probability mean), and an optional independent
probability-mean check for each family. Optional [test-set evaluation](EVALUATION.md)
computes accuracy and macro-F1 with user-provided labels and compares with the
recorded results; it is separate from training and member selection.
It does not provide a reproduction workflow for other experiments or every
thesis table and figure. Use the local inputs and outputs documented in
[REPRODUCE.md](REPRODUCE.md).
