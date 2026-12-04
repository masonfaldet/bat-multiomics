# Analysis package

The `analysis/` package reads assay data from the BATDB PostgreSQL database,
runs per-assay preprocessing and statistics, and builds multi-assay feature
networks with module scoring.

## Entry points

| Script | Purpose |
|---|---|
| `summarize_db.py` | Sample counts and available preprocessing runs. |
| `export_assay_matrix.py` | Export one assay and preprocessing run to matrix and metadata CSV files. |
| `run_analysis.py` | Per-assay preprocessing, visualisation, clustering, and differential testing. |
| `network_analysis.py` | Multi-assay networks, modules, module scores, and module association tests. |
| `permutation_null.py` | Permutation null for module association statistics. |
| `export_top_modules.py` | Ranked export of top modules and their features. |
| `plot_top_2_modules.py` | Three-panel figure of the two top-ranked modules. |
| `plot_permutation_null.py` | Figure of the permutation null against the observed statistic. |
| `plot_paper_figures.py` | Standalone manuscript panels for a given network run. |
| `module_plotter.py` | Path-editable helper for PCA plots of module scores. |

## Database access

Connection settings are read by `analysis/db.py` from `DATABASE_URL`, either
exported or set in a local `.env` file:

```bash
export DATABASE_URL="postgresql://username:password@localhost:5432/bat_multiomics"
```

## Database summary and matrix export

```bash
python analysis/summarize_db.py --output-csv out/db_summary.csv
```

```bash
python analysis/export_assay_matrix.py \
  --assay-type LP \
  --preprocess-id 1 \
  --output-root out/analysis
```

Supported assay types are `LP`, `LN`, `MP`, `MN`, `P`, and `T`. Outputs are
written to `out/analysis/<ASSAY>_pre<preprocess_id>_<run_name>_<release_label>/`.

## Per-assay analysis

```bash
python analysis/run_analysis.py \
  --assay-type LP \
  --preprocess-id 1
```

Proteomics with peptide-count filtering:

```bash
python analysis/run_analysis.py \
  --assay-type P \
  --preprocess-id 5 \
  --protein-min-peptides 2 \
  --protein-peptide-rule any
```

Transcriptomics:

```bash
python analysis/run_analysis.py \
  --assay-type T \
  --preprocess-id 6 \
  --imputer median
```

### Processing steps

1. Query the assay's long-format SQL view and build the sample table, feature
   table, and raw abundance matrix.
2. Filter proteomics features by peptide count (optional).
3. Recode exact zeros as missing (`--zero-as-missing`).
4. Filter features by groupwise missingness.
5. Normalise each sample's scale (`--sample-normalization`).
6. Impute and log2-transform.
7. Standard-scale.
8. Run visualisation, clustering, and differential tests.

### Zeros

`--zero-as-missing auto` (default) recodes exact zeros as missing for `LP`,
`LN`, `MP`, `MN`, and `P`, where a zero is a non-detect, and leaves transcript
counts unchanged. `yes` and `no` override this.

### Sample normalisation

`--sample-normalization auto` (default) applies probabilistic quotient
normalisation (PQN) to `LP`, `LN`, `MP`, and `MN`. Proteomics and
transcriptomics are normalised upstream and are left unchanged. Each sample is
divided by

```text
s_i = median_j (x_ij / r_j),    r_j = median_i x_ij
```

with the median taken over the features observed in sample `i` and the factors
rescaled to geometric mean 1. The factors are written to
`data/sample_normalization_factors.csv`, and
`data/filtered_abundance_matrix.csv` holds the normalised values.

### Missingness filter

| Option | Default | Meaning |
|---|---|---|
| `--missing-group-cols` | `condition time_hours` | Columns defining the groups. |
| `--missing-min-prop` | `0.6` | Minimum observed proportion within a group. |
| `--missing-min-group-n` | `3` | Groups smaller than this are not evaluated. |
| `--missing-require-all-groups` | | Keep a feature only if every group passes. |
| `--missing-allow-any-group` | | Keep a feature if at least one group passes. |

### Imputation

| `--imputer` | Sequence |
|---|---|
| `median`, `knn` | log2 transform, impute, standard scale |
| `two_step_label_agnostic` (default) | minimum-value fill with noise for high-missingness features, KNN impute, log2 transform, standard scale |

### Differential tests

`--global-factors` lists the factors to test (default
`group_label condition time_hours condition_adj_time`). `--global-method` is
`anova` (default) or `kruskal`. Results are written to
`stats/global_differential_<factor>.csv` with Benjamini-Hochberg q-values.

`group_label` merges the control time points into a single level, so it
responds to time as well as to condition. `condition_adj_time` isolates the
condition effect. It is a nested-model F test rather than a metadata column,
and requires `--global-method anova`:

```text
full model      one mean per (condition, time_hours) cell     k_f parameters
reduced model   one mean per time_hours                       k_r parameters
F = [(RSS_r - RSS_f) / (k_f - k_r)] / [RSS_f / (n - k_f)]
```

Effect sizes in this file are partial (`eta_sq = SS_effect / RSS_r`), and
`max_group_mean_diff` is the largest difference between two conditions at the
same time point.

### Outputs

```text
<ASSAY>_pre<preprocess_id>_<run_name>_<release_label>/
├── analysis_manifest.json
├── data/
│   ├── sample_data.csv
│   ├── sample_metadata.csv
│   ├── feature_data.csv
│   ├── feature_metadata.csv
│   ├── raw_abundance_matrix.csv
│   ├── filtered_abundance_matrix.csv
│   ├── sample_normalization_factors.csv          (PQN only)
│   ├── transformed_matrix_log2_imputed.csv
│   └── preprocessed_matrix_log2_imputed_scaled.csv
├── plots/
│   ├── pca_by_<factor>.png
│   ├── laplacian_eigenmap_by_<factor>.png
│   ├── lda_by_<factor>.png
│   ├── sample_correlation_heatmap.png
│   ├── sample_distance_heatmap.png
│   ├── hierarchical_clustering_dendrogram.png
│   ├── agglomerative_cluster_vs_group_label.png
│   └── top_variable_features_heatmap.png
└── stats/
    ├── global_differential_<factor>.csv
    ├── pca_scores.csv
    ├── pca_explained_variance.csv
    ├── laplacian_eigenmap_coordinates.csv
    ├── lda_scores.csv
    ├── lda_explained_variance.csv
    ├── sample_correlation_matrix.csv
    ├── sample_distance_matrix.csv
    ├── hierarchical_clustering_leaf_order.csv
    ├── top_variable_features_heatmap_matrix.csv
    ├── agglomerative_cluster_assignments.csv
    ├── agglomerative_cluster_metrics.csv
    └── agglomerative_cluster_vs_group_label.csv
```

## Network and module analysis

`network_analysis.py` selects the top features of each assay, aligns samples
across assays, builds one feature network per sample group, and derives
modules from each network.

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
  --module-min-size 2 \
  --module-score-method pc1 \
  --module-test-factors condition_adj_time condition time_hours group_label \
  --module-test-method anova
```

### Arguments

Required. `--assay` and `--global-differential-analysis` must have the same
length and order.

| Option | Values |
|---|---|
| `--assay` | One or more assay codes. |
| `--global-differential-analysis` | One `global_differential_<factor>.csv` per assay. |
| `--top-k` | Features selected per assay. |
| `--group-by` | `group_label`, `condition`, `time_hours`, `condition_adj_time`. The factor the features are ranked on. |
| `--adjacency` | `spearman`, `partial_correlation`. |

Optional.

| Option | Default | Meaning |
|---|---|---|
| `--network-group-by` | `--group-by`, or `condition` for `condition_adj_time` | Metadata column defining the per-group networks. |
| `--min-network-samples` | `8` | Groups with fewer samples are skipped. |
| `--collapse-isotopologues` | off | Reduce isotopologue series before ranking. |
| `--module-target-size` | `12` | Target module size when splitting large components. |
| `--module-min-size` | `2` | Smaller modules are not retained. |
| `--module-score-method` | `pc1` | `pc1` or `mean_z`. |
| `--module-test-factors` | `condition time_hours group_label` | Factors to test module scores against. |
| `--module-test-method` | `anova` | `anova` or `kruskal`. `condition_adj_time` always uses the nested F test. |
| `--coherence-draws` | `1000` | Random feature sets per module size for the coherence test (0 disables). |
| `--seed` | `0` | Seed for the coherence test. |
| `--output-dir` | see Outputs | Output directory. |

### Feature selection

Features are ranked within each assay by q-value, then p-value, then effect
size, and the top `--top-k` are kept. Selected features receive network-wide
identifiers of the form `<ASSAY>:<feature_id>`.

### Isotopologue collapsing

LC-MS peak tables often report the 13-C isotopologues of one molecule as
separate features. `--collapse-isotopologues` reduces each series to its
lowest-m/z member before ranking, so the selection returns `--top-k` distinct
molecules. Two features are merged when all of the following hold:

| Criterion | Option | Default |
|---|---|---|
| Retention-time difference at most | `--isotope-rt-tol` | `0.05` min |
| m/z difference within tolerance of `n x 1.0033548 / z` | `--isotope-mz-tol` | `0.012` |
| Pearson correlation of abundance profiles at least | `--isotope-min-corr` | `0.90` |

`n` ranges from 1 to 4 and `z` from 1 to `--isotope-max-charge` (default 2).
Assays without `mz` and `rt` columns are unaffected. Dropped features are
listed in `selected_features/collapsed_isotopologues.csv`.

### Networks

One network is built for each level of the network grouping column. For
Spearman networks an edge is kept when its Benjamini-Hochberg q-value is at
most 0.10 and `|rho|` is at least the 85th percentile of `|rho|` over all
pairs, with that percentile clipped to `[0.3, 0.8]`. If this retains too few
edges, the top decile of `|rho|` is used instead; the rule applied is recorded
in the manifest.

Edge p-values are exact (full permutation distribution) for up to 9 samples
and use the t approximation above that.

Groups with fewer than `--min-network-samples` samples are skipped and listed
under `skipped_groups` in the manifest. The smallest two-sided p-value a
Spearman correlation can attain is `2/n!`, which at small `n` cannot pass a
multiplicity correction over all feature pairs.

Pairwise differential networks are the differences between the group
networks.

### Modules and scores

Modules are the connected components of each thresholded network. A component
larger than `--module-target-size` is split by average-linkage clustering on
`1 - |weight|`. Module identifiers have the form `<group>__M<nn>`.

Modules are detected within one group's network and scored on every sample.
The `pc1` score is the first principal component of the module's standardised
features, signed to correlate positively with their mean; `mean_z` is the mean
of the standardised features.

Module scores are tested against each factor in `--module-test-factors`.
Results are written to `modules/module_score_associations.csv`.

### Module coherence

Every selected feature is associated with the ranking factor, so a score built
from any subset of them is too. The coherence test asks whether a module's
members co-vary more than an arbitrary subset does. It compares the variance
fraction explained by the module's first principal component with the same
quantity for `--coherence-draws` random feature sets of equal size drawn from
the selected features. The module summary reports `coherence_evr`,
`coherence_null_median`, and `p_coherence`.

### Outputs

Default output directory:

```text
<first_analysis_run>/stats/network_analysis/<assays>_<group_by>[_net-<network_group_by>]_<adjacency>_top<k>[_deiso]/
```

`_net-<network_group_by>` is added when the network grouping differs from its
default, and `_deiso` when isotopologues are collapsed.

```text
├── network_manifest.json
├── selected_features/
│   ├── top_features.csv
│   └── collapsed_isotopologues.csv       (when features are dropped)
├── adjacency_matrices/
│   ├── adjacency_<group>.csv
│   ├── adjacency_thresholded_<group>.csv
│   └── differential_<group1>_minus_<group2>.csv
├── plots/
│   ├── network_<group>.png
│   ├── laplacian_eigenmap_<group>.png
│   ├── differential_<group1>_minus_<group2>.png
│   └── laplacian_eigenmap_differential_<group1>_minus_<group2>.png
└── modules/
    ├── module_assignments_all_groups.csv
    ├── module_summary_all_groups.csv
    ├── module_feature_loadings.csv
    ├── module_score_associations.csv
    ├── assignments/module_assignments_<group>.csv
    ├── summaries/module_summary_<group>.csv
    ├── scores/module_scores_wide.csv
    ├── scores/module_scores_long.csv
    ├── permutation_null/                 (permutation_null.py)
    ├── top_modules/                      (export_top_modules.py)
    └── plots/                            (plot_top_2_modules.py)
```

The manifest records the assays, selected features, sample alignment,
thresholds, module settings, and differential-network summaries. Node
positions in network plots are a layout aid and carry no metric meaning.

### Sample alignment

Networks use the samples shared by all requested assays. When an assay covers
fewer samples than the others, including it reduces every group; choose a
grouping whose groups remain at or above `--min-network-samples`.

## Permutation null

Features are selected on the same factor the module scores are tested
against, so the p-values in `module_score_associations.csv` are not calibrated.
`permutation_null.py` repeats the full procedure (feature ranking, selection,
network construction, module detection, scoring, and testing) on permuted
labels to obtain a null distribution that accounts for selection.

```bash
python analysis/permutation_null.py \
  --network-dir out/analysis/<run>/stats/network_analysis/<network_dir> \
  --n-permutations 1000
```

All settings are read from the run's `network_manifest.json`. The script first
recomputes the unpermuted statistics and stops if they do not match
`module_score_associations.csv`.

| Run type | Permutation | Statistic |
|---|---|---|
| `condition_adj_time` | Condition labels permuted within each time point | Nested F |
| Metadata column | Labels permuted across all samples | One-way F |

Outputs, in `<network-dir>/modules/permutation_null/`:

```text
permutation_null_summary.csv   observed and null statistics with empirical p-values
permutation_null_draws.csv     per-permutation max_F and F_at_rank_k
```

`max_F` is the largest module F in a run. `F_at_rank_k` is the F of the k-th
ranked module (`--rank`, default 10). Empirical p-values use the add-one
estimator.

`export_top_modules.py` reads the draws when present and adds
`p_permutation_fwer`, each module's F compared with the distribution of
per-permutation maxima. This max-statistic p-value controls the family-wise
error rate over modules and accounts for feature selection. It is valid under
the complete null of no effect, so it establishes that a module's score carries
signal; whether the module's membership is specific is addressed by
`p_coherence`.

## Top-module export

```bash
python analysis/export_top_modules.py \
  --network-dir out/analysis/<run>/stats/network_analysis/<network_dir> \
  --factor condition_adj_time \
  --max-jaccard 0.25 \
  --top-n 10
```

Outputs, in `<network-dir>/modules/top_modules/`:

```text
top<N>_modules_<factor>_summary.csv    one row per module
top<N>_modules_<factor>_features.csv   one row per module feature
```

The feature table includes the source SQL view, the network-wide feature
identifier, assay-specific annotation, the feature's loading in the module
score, and the module-level statistics.

| Option | Meaning |
|---|---|
| `--factor` | Factor to rank on (default `group_label`). |
| `--top-n` | Number of modules to export (default 10). |
| `--max-jaccard` | Drop a module whose feature set has Jaccard overlap above this value with a better-ranked retained module. |
| `--one-module-per-network-group` | Keep only the best-ranked module of each network group. |

A feature belongs to one module in each group's network, so the same signal
can appear once per network. `--max-jaccard` removes these repeats; the overlap
is reported as `max_jaccard_with_higher_ranked`.

The `q_value` in `module_score_associations.csv` is a Benjamini-Hochberg
correction within one network group. The export recomputes it over all modules
tested against the factor (`q_value_global`) and ranks on that value; the
original is kept as `q_value_within_network_group`.

## Figures

`plot_top_2_modules.py` draws the sample scores of the two top-ranked modules.
`--factor` must be a sample metadata column present in the module score table.

```bash
python analysis/plot_top_2_modules.py \
  --network-dir out/analysis/<run>/stats/network_analysis/<network_dir> \
  --factor group_label
```

| Panel | Content |
|---|---|
| a | Scatter of the two module scores, coloured by condition and shaped by time point. |
| b, c | Scores of each module across the levels of the ranking factor. |

Figures are written as PNG and PDF with a `_plotdata.csv` file of the plotted
values. Control levels are merged to match the tested groups.

| Option | Meaning |
|---|---|
| `--color-by`, `--marker-by` | Metadata columns mapped to colour and marker. |
| `--formats` | Output formats (default `png pdf`). |
| `--figsize`, `--dpi` | Figure size in inches and raster resolution. |
| `--ellipses` | Per-condition 95% confidence ellipses. |
| `--annotate-provenance` | Footer recording the source directory. |

`plot_permutation_null.py` plots the permutation null against the observed
statistic for a network run:

```bash
python analysis/plot_permutation_null.py \
  --network-dir out/analysis/<run>/stats/network_analysis/<network_dir>
```
