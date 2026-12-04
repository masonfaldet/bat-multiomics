# BATDB

[![CI](https://github.com/masonfaldet/bat-multiomics/actions/workflows/ci.yml/badge.svg)](https://github.com/masonfaldet/bat-multiomics/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

BATDB is a PostgreSQL and Python package for a bat multi-omics study. It loads
assay-level data into a relational database, exports analysis-ready matrices,
runs per-assay statistical analyses, and builds multi-assay network and module
analyses.

| Code | Assay |
|---|---|
| `LP` | Lipidomics, positive mode |
| `LN` | Lipidomics, negative mode |
| `MP` | Metabolomics, positive mode |
| `MN` | Metabolomics, negative mode |
| `P` | Proteomics |
| `T` | Transcriptomics |

## Features

**Database**

- Schema for sample metadata, preprocessing runs, features, and abundances or counts.
- One long-format SQL view per assay.
- Loaders for sample metadata, LC-MS peak lists, proteomics tables, and featureCounts output.
- Versioned preprocessing runs through the `preprocessing_run` table.

**Per-assay analysis**

- Missingness filtering, with zeros treated as missing for LC-MS and proteomics.
- Optional peptide-count filtering for proteomics.
- Probabilistic quotient normalisation for LC-MS assays.
- Log2 transformation, imputation (median, KNN, or two-step), and standard scaling.
- PCA, Laplacian Eigenmaps, LDA, clustering, and heatmaps.
- Differential testing by `group_label`, `condition`, `time_hours`, or
  `condition_adj_time` (the condition effect adjusted for time).

**Multi-assay network and module analysis**

- Top-feature selection per assay, with optional isotopologue collapsing.
- Spearman or partial-correlation networks per sample group, and pairwise differential networks.
- Module detection, sample-level module scores, and association tests.
- Permutation null covering the whole selection procedure.
- Module coherence test and redundancy-filtered export of top modules.

Methods and options are documented in [`analysis/README.md`](analysis/README.md).

## Repository layout

```text
.
├── analysis/                  analysis package and CLI entry points
├── config/                    pipeline and preprocessing configuration templates
├── scripts/                   database loading scripts
├── sql/                       schema and views
├── batdb_one_click_reset_load_analyze.sh
├── Makefile
├── pyproject.toml
├── requirements.txt
└── requirements-dev.txt
```

## Requirements

- Python 3.9 or later
- PostgreSQL, with the `psql`, `dropdb`, and `createdb` command-line tools
- GNU Make

Python dependencies are listed in `requirements.txt`. `requirements-dev.txt`
adds `ruff` for linting.

## Installation

```bash
make setup
```

This creates `.venv`, installs `requirements.txt`, and copies the configuration
templates to `.env` and `config/pipeline.env` if they do not exist.

Equivalent manual steps:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
cp config/pipeline.env.example config/pipeline.env
```

Set the database connection in `.env`, or export it directly:

```bash
DATABASE_URL=postgresql://username:password@localhost:5432/bat_multiomics
```

## Full pipeline

`batdb_one_click_reset_load_analyze.sh` rebuilds the database and runs every
analysis step. It reads its settings (data paths, preprocessing-run metadata,
analysis parameters) from `config/pipeline.env`. Paths may be absolute or
relative to the repository root. `.env` and `config/pipeline.env` are
gitignored.

```bash
./batdb_one_click_reset_load_analyze.sh
```

`make pipeline` runs the same script.

> **Warning:** the script resets the target database. `RESET_MODE` in
> `config/pipeline.env` selects between dropping the database and dropping the
> `public` schema.

Steps:

1. Create and activate the virtual environment if needed.
2. Reset the database and create tables and views.
3. Load the sample manifest.
4. Register one preprocessing run per assay.
5. Load the LP, LN, MP, MN, P, and T data.
6. Print a database summary.
7. Run `analysis/run_analysis.py` for each assay.
8. Run `analysis/network_analysis.py` for each configured grouping factor.
9. Run `analysis/permutation_null.py` and `analysis/export_top_modules.py` for
   each network run.

The default network configuration is `--group-by condition_adj_time`: features
are ranked on the time-adjusted condition effect and one network is built per
condition.

Outputs:

```text
out/
├── resolved_sample_manifest.csv
└── analysis/
    └── <ASSAY>_pre<preprocess_id>_<run_name>_<release_label>/
        ├── data/
        ├── plots/
        └── stats/
            └── network_analysis/
```

## Manual usage

### Database

```bash
make schema
make views
```

or

```bash
psql "$DATABASE_URL" -f sql/001_schema.sql
psql "$DATABASE_URL" -f sql/002_views.sql
```

### Loading

Load the sample table:

```bash
python scripts/load_samples.py \
  --lipid-metadata path/to/lipid_metadata.csv \
  --proteomics-metadata path/to/proteomics_metadata.csv \
  --output-csv out/resolved_sample_manifest.csv
```

Register a preprocessing run:

```bash
python scripts/register_preprocessing_run.py \
  --assay-type LP \
  --run-name lp_release \
  --description "LP load" \
  --software-name unknown \
  --software-version unknown \
  --git-commit manual \
  --created-by collaborator \
  --params-json config/preprocessing_params.example.json \
  --is-release \
  --release-label v1
```

Load an LC-MS or proteomics table:

```bash
python scripts/load_assay_from_peaklist.py \
  --assay-type LP \
  --preprocess-id <LP_PREPROCESS_ID> \
  --input path/to/lipid_positive_peaklist.csv
```

Load featureCounts output:

```bash
python scripts/load_transcript_featurecounts.py \
  --preprocess-id <T_PREPROCESS_ID> \
  --input path/to/featurecounts_directory_or_zip
```

Summarise the database:

```bash
python analysis/summarize_db.py
```

### Analysis

Per-assay analysis:

```bash
python analysis/run_analysis.py \
  --assay-type LP \
  --preprocess-id 1
```

Matrix export only:

```bash
python analysis/export_assay_matrix.py \
  --assay-type LP \
  --preprocess-id 1
```

Multi-assay network and module analysis:

```bash
python analysis/network_analysis.py \
  --assay P MP MN LP LN \
  --global-differential-analysis \
    out/analysis/P_pre5_p_release_v1/stats/global_differential_condition_adj_time.csv \
    out/analysis/MP_pre3_mp_release_v1/stats/global_differential_condition_adj_time.csv \
    out/analysis/MN_pre4_mn_release_v1/stats/global_differential_condition_adj_time.csv \
    out/analysis/LP_pre1_lp_release_v1/stats/global_differential_condition_adj_time.csv \
    out/analysis/LN_pre2_ln_release_v1/stats/global_differential_condition_adj_time.csv \
  --top-k 30 \
  --group-by condition_adj_time \
  --adjacency spearman \
  --collapse-isotopologues \
  --module-target-size 10 \
  --module-test-factors condition_adj_time condition time_hours group_label
```

Permutation null for the module statistics:

```bash
python analysis/permutation_null.py \
  --network-dir out/analysis/P_pre5_p_release_v1/stats/network_analysis/P__MP__MN__LP__LN_condition_adj_time_spearman_top30_deiso \
  --n-permutations 1000
```

Export of the top modules and their features:

```bash
python analysis/export_top_modules.py \
  --network-dir out/analysis/P_pre5_p_release_v1/stats/network_analysis/P__MP__MN__LP__LN_condition_adj_time_spearman_top30_deiso \
  --factor condition_adj_time \
  --max-jaccard 0.25 \
  --top-n 10
```

## Database schema

Tables:

- `sample`
- `preprocessing_run`
- `lipid_feature`, `lipid_abundance`
- `metabolite_feature`, `metabolite_abundance`
- `protein_feature`, `protein_abundance`
- `transcript_feature`, `transcript_counts`

Views `v_lp_long`, `v_ln_long`, `v_mp_long`, `v_mn_long`, `v_p_long`, and
`v_t_long` join sample, preprocessing, and feature metadata with the abundance
or count values for each assay.

## Development

Continuous integration runs `ruff`, a Python byte-compile check, and a shell
syntax check on every push and pull request. It has no database and does not
run the pipeline. See [`CONTRIBUTING.md`](CONTRIBUTING.md) for setup and lint
commands.

Raw data, generated outputs, virtual environments, and local configuration are
excluded by `.gitignore`.

## License

Released under the [MIT License](LICENSE).
