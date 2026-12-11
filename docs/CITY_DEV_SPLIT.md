# Preserved City-Dev split records

The published City-Dev partition and its reconstruction script are retained for
reference and for recreating the development/validation subset locally.
They describe the training/development rows used to select the final members and
stopping epochs and to fit normalization statistics.

**This is not a step in final ensemble training or inference.** Both final ensembles
use all 352,366 `training.h5` rows, the supplied ten-member configurations, and the
supplied normalization. Follow [REPRODUCE.md](REPRODUCE.md) for that workflow.
The release does not include candidate-search training or subset-selection scripts.

## Records

- [City-Dev split](../configs/citydev/citydev_split.json): 32 training cities
  with 274,400 rows and 10 development cities with 77,966 rows.
- [Validation row list](../configs/citydev/citydev_validation_rows_0based.txt):
  the same 77,966 development rows as plain text, one sorted, zero-based
  `training.h5` row index per line, with no header. It is a subset of the
  original training file, not the publisher's `validation.h5`. For MATLAB
  one-based indexing, add 1 to each listed value.
- [Normalization](../configs/citydev/citydev_normalization.json): per-channel
  statistics fitted only on City-Dev training rows; also reused in final full-data training.
- [Geographic separation record](../configs/citydev/citydev_geography_audit.json):
  the recorded separation check for the published partition.
- Final full-training rows are generated as `0..352365` from each ensemble
  configuration when a run is prepared; they are not another user-maintained config.

## Reconstruct the published row membership

Use the [local setup and data paths](REPRODUCE.md#inputs-and-environment).
Only this reference step additionally needs `training_geo.h5`. Run from the repository
root in the same Bash session:

```bash
uv run --frozen python -m scripts.data.recreate_citydev_split \
  --data-dir "$LCZ_DATA_DIR" \
  --frozen-split configs/citydev/citydev_split.json \
  --output outputs/citydev/split.json
```

Choose an unused output path. The script reads `training.h5` and `training_geo.h5`,
assigns rows to the published city groups, checks complete disjoint coverage, and
compares every row ID and per-class count with the supplied split. It then copies the
verified split record. It does not refit normalization, use official validation/test
labels, train a model, search for members, or change the final ensembles.

## Export the validation images and labels locally

The publication plan provides split records and reconstruction code only: no
LCZ42 data or extracted validation dataset is uploaded to GitHub or Zenodo.
The command above recreates row membership without exporting sensor data or labels.

An optional local HDF5 copy uses `--validation-h5` together with explicit
`--source-url` and `--source-license-url` arguments. See
[DATA_LICENSE.md](DATA_LICENSE.md#optional-local-data-copy) for the full command,
output layout, and the differing mediaTUM v4.2 / Hugging Face license declarations.
The result is our subset of `training.h5`, not official `validation.h5`.
The script does not upload data or establish redistribution permission.
