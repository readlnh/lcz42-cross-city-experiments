# LCZ42 data licensing and validation-set reconstruction

Checked on 2026-12-03. The repository code and documentation remain under the
[MIT License](../LICENSE). MIT does not replace the terms covering LCZ42 images,
labels, geolocation data, or external model weights.

## Different source declarations

| Dataset source | Published license declaration |
| --- | --- |
| [mediaTUM v4.2 (patches and labels with geolocation)](https://mediatum.ub.tum.de/1836598?v=2), [release DOI](https://doi.org/10.14459/2025mp1836598.002) | **CC BY-SA 4.0**, linked from the release page. |
| [Publisher's Hugging Face copy](https://huggingface.co/datasets/zhu-xlab/So2Sat-LCZ42), [raw dataset card](https://huggingface.co/datasets/zhu-xlab/So2Sat-LCZ42/raw/main/README.md) | **CC BY 4.0** in the card metadata; the card describes a copy of the fourth version. |

These declarations differ. Do not apply the Hugging Face declaration to every
LCZ42 download or label mediaTUM v4.2 as CC BY 4.0. Use the actual release and
its accompanying notices when recording a source. The project copy's README
and checksum-list text matched the mediaTUM v4.2 download's corresponding files
byte for byte. This was a small-metadata check, not a verification of the large
sensor files or a review of the original download agreement.

Both [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/legalcode.en) and
[CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/legalcode.en) permit
sharing subject to their conditions, including attribution, preserving supplied
notices, and identifying changes. BY-SA adds ShareAlike obligations for adapted
material, including applicable database adaptations. Whether a particular subset
constitutes adapted material needs a separate assessment; selecting rows does not
make the source images and labels our own data. This check does not resolve the
difference between the two publisher declarations or authorize a data deposit.

## Current publication plan: records and code only

**We do not upload LCZ42 sensor data, labels, geolocation files, or an extracted
City-Dev validation dataset to GitHub or Zenodo.** We provide the split records
and reconstruction script, and users obtain the original files from the dataset
provider under the applicable terms. The final ensemble workflow remains in
[REPRODUCE.md](REPRODUCE.md); City-Dev reconstruction is optional.

If a future release includes data, first confirm the source-specific permissions
and resolve conflicting terms with the provider or institution. Preserve upstream
notices, identify the source/version and changes, credit the creators and the
[dataset publication](https://doi.org/10.1109/MGRS.2020.2964708), and use the
applicable dataset license rather than MIT or a blanket CC BY 4.0 declaration.
[Zenodo's terms](https://about.zenodo.org/terms/) leave intellectual-property
compliance with the uploader.

## Reconstruct the split without exporting data

Here **our validation set** means the 77,966-row City-Dev **dev** subset of
`training.h5`, not the publisher's separate `validation.h5` or `testing.h5`.
The city groups, row IDs, and label counts are fixed by the
[City-Dev split record](../configs/citydev/citydev_split.json).
For a simple list of the same validation rows, see the
[zero-based text file](../configs/citydev/citydev_validation_rows_0based.txt):
one `training.h5` row index per line, in ascending order, without a header.
Final ensemble training uses all 352,366 training rows, not exported subset files.

Obtain the original sensor data and corrected `training_geo.h5` from the provider,
and set `LCZ_DATA_DIR` as described in
[REPRODUCE.md](REPRODUCE.md#inputs-and-environment). From the repository root:

```bash
uv run --frozen python -m scripts.data.recreate_citydev_split \
  --data-dir "$LCZ_DATA_DIR" \
  --frozen-split configs/citydev/citydev_split.json \
  --output outputs/citydev/split.json
```

Choose an unused output path. The script verifies the published city partition,
every row ID, and class counts using only the two training files, then writes
the verified split record. This command does not export sensor data or labels.

## Optional local data copy

For a local copy of the dev rows, add `--validation-h5` and explicitly supply the
actual source URL and its license URL. For a **mediaTUM v4.2** source:

```bash
uv run --frozen python -m scripts.data.recreate_citydev_split \
  --data-dir "$LCZ_DATA_DIR" \
  --output outputs/citydev/split.json \
  --validation-h5 outputs/citydev/citydev_validation.h5 \
  --source-url 'https://doi.org/10.14459/2025mp1836598.002' \
  --source-license-url 'https://creativecommons.org/licenses/by-sa/4.0/'
```

Use a new split output path if you already ran the record-only command. For an
actual Hugging Face download, supply that dataset's URL and its declared
`https://creativecommons.org/licenses/by/4.0/` URL instead; this does not resolve
the conflicting declarations for a future redistribution. Neither source nor
license is inferred from filenames, and the script does not check legal permission.
User-supplied values are recorded separately as `export_source_url` and
`export_source_license_url`; existing upstream license/credit attributes are
preserved. These metadata fields are not redistribution authorization.

The local HDF5 contains raw `sen1`, `sen2`, and `label` values in ascending
source-row order, with original dtypes, N-first sensor/one-hot label layout,
unchanged vector labels, and `row_index_0_based`. No normalization, augmentation,
channel selection, or label remapping is applied. Copying uses CPU and bounded
batches (the reconstruction script's `--batch-size`, default 256), with no GPU,
automatic download, training, inference, or upload. Outputs must be unused; the HDF5 is prepared under a
`.partial` name and renamed after completion. After forced termination, remove
only your own incomplete `.partial` file before retrying.

The exporter is checked with small synthetic CPU fixtures. A full export from
original LCZ42 files and full training/inference experiments have not been run
as part of this licensing correction.
