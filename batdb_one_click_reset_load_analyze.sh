#!/usr/bin/env bash
set -euo pipefail

###############################################################################
# BATDB full reset + repopulate + analysis bootstrap script
#
# One-click usage:
#   1. cp config/pipeline.env.example config/pipeline.env   (edit as needed)
#   2. cp .env.example .env                                 (set DATABASE_URL)
#   3. ./batdb_one_click_reset_load_analyze.sh
#
# What this script does:
#   1. Activates the project virtualenv
#   2. Deletes and recreates the database (or resets the public schema)
#   3. Creates SQL schema and views
#   4. Loads the sample manifest
#   5. Registers one preprocessing run per assay and captures preprocess IDs
#   6. Loads LP, LN, MP, MN, P, and T into the database
#   7. Runs per-assay analysis/run_analysis.py for all assays
#   8. Runs multi-assay analysis/network_analysis.py for selected grouping factors
#   9. Calibrates each network run with analysis/permutation_null.py and exports
#      its top non-redundant modules with analysis/export_top_modules.py
#
# Assumptions:
#   - PostgreSQL command-line tools are installed: psql, dropdb, createdb.
#   - The data files referenced in config/pipeline.env exist.
###############################################################################

################################# CONFIG #######################################
# PROJECT_ROOT is derived from this script's location so the pipeline runs
# the same way regardless of where the repo is checked out.
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# Load machine/dataset-specific settings from config/pipeline.env (gitignored).
PIPELINE_CONFIG="$PROJECT_ROOT/config/pipeline.env"
if [[ ! -f "$PIPELINE_CONFIG" ]]; then
  echo "ERROR: $PIPELINE_CONFIG not found." >&2
  echo "       Create it from the template: cp config/pipeline.env.example config/pipeline.env" >&2
  exit 1
fi
# shellcheck source=config/pipeline.env.example
source "$PIPELINE_CONFIG"

# Virtual environment inside the repo (overridable via config/pipeline.env).
VENV_DIR="${VENV_DIR:-$PROJECT_ROOT/.venv}"

# DATABASE_URL used by the repo's Python scripts. Prefer an already-exported
# environment variable; otherwise fall back to a project-root .env file.
if [[ -z "${DATABASE_URL:-}" && -f "$PROJECT_ROOT/.env" ]]; then
  set -a
  # shellcheck source=.env.example
  source "$PROJECT_ROOT/.env"
  set +a
fi
if [[ -z "${DATABASE_URL:-}" ]]; then
  echo "ERROR: DATABASE_URL is not set." >&2
  echo "       Export it, or create .env from the template: cp .env.example .env" >&2
  exit 1
fi

# Resolve a path from config/pipeline.env against PROJECT_ROOT unless already absolute.
resolve_path() {
  local path="$1"
  [[ "$path" = /* ]] && { echo "$path"; return; }
  echo "$PROJECT_ROOT/$path"
}

LIPID_METADATA="$(resolve_path "$LIPID_METADATA")"
PROTEOMICS_METADATA="$(resolve_path "$PROTEOMICS_METADATA")"
LP_INPUT="$(resolve_path "$LP_INPUT")"
LN_INPUT="$(resolve_path "$LN_INPUT")"
MP_INPUT="$(resolve_path "$MP_INPUT")"
MN_INPUT="$(resolve_path "$MN_INPUT")"
P_INPUT="$(resolve_path "$P_INPUT")"
T_INPUT="$(resolve_path "$T_INPUT")"
PARAMS_JSON="$(resolve_path "$PARAMS_JSON")"
ANALYSIS_OUTPUT_ROOT="$(resolve_path "$ANALYSIS_OUTPUT_ROOT")"

# GIT_COMMIT="auto" resolves to the current commit hash of this checkout.
if [[ "${GIT_COMMIT:-}" == "auto" ]]; then
  GIT_COMMIT="$(cd "$PROJECT_ROOT" && git rev-parse --short HEAD 2>/dev/null || echo "unknown")"
fi

################################ END CONFIG ####################################

require_cmd() {
  command -v "$1" >/dev/null 2>&1 || { echo "ERROR: required command not found: $1" >&2; exit 1; }
}

slugify() {
  python - "$1" <<'PY'
import re, sys
text = sys.argv[1].strip().replace(' ', '_')
text = re.sub(r'[^A-Za-z0-9._-]+', '_', text)
print(text.strip('_') or 'run')
PY
}

analysis_dir_for_run() {
  local assay_type="$1"
  local preprocess_id="$2"
  local run_name="$3"
  local release_label="$4"
  local run_slug release_slug
  run_slug="$(slugify "$run_name")"
  release_slug="$(slugify "$release_label")"
  echo "$ANALYSIS_OUTPUT_ROOT/${assay_type}_pre${preprocess_id}_${run_slug}_${release_slug}"
}

parse_database_url() {
  eval "$(python - <<'PY'
from urllib.parse import urlparse, unquote
import os, shlex
url = os.environ['DATABASE_URL']
u = urlparse(url)
if u.scheme not in ('postgresql', 'postgres'):
    raise SystemExit(f'Unsupported DATABASE_URL scheme: {u.scheme}')
db_name = u.path.lstrip('/')
if not db_name:
    raise SystemExit('DATABASE_URL is missing a database name')
vals = {
    'DB_HOST': u.hostname or 'localhost',
    'DB_PORT': str(u.port or 5432),
    'DB_USER': unquote(u.username or ''),
    'DB_PASSWORD': unquote(u.password or ''),
    'DB_NAME': db_name,
}
for k, v in vals.items():
    print(f'{k}={shlex.quote(v)}')
PY
)"
  export DB_HOST DB_PORT DB_USER DB_PASSWORD DB_NAME
}

reset_database() {
  echo
  echo "==> Resetting database using RESET_MODE=$RESET_MODE"
  parse_database_url
  export PGPASSWORD="$DB_PASSWORD"

  if [[ "$RESET_MODE" == "dropdb" ]]; then
    dropdb --if-exists -h "$DB_HOST" -p "$DB_PORT" -U "$DB_USER" "$DB_NAME" || true
    createdb -h "$DB_HOST" -p "$DB_PORT" -U "$DB_USER" "$DB_NAME"
  elif [[ "$RESET_MODE" == "schema" ]]; then
    psql "$DATABASE_URL" -v ON_ERROR_STOP=1 -c "DROP SCHEMA IF EXISTS public CASCADE; CREATE SCHEMA public;"
  else
    echo "ERROR: RESET_MODE must be 'dropdb' or 'schema'" >&2
    exit 1
  fi
}

register_preprocess() {
  local assay_type="$1"
  local run_name="$2"
  local description="$3"
  local software_name="$4"
  local software_version="$5"

  python "$PROJECT_ROOT/scripts/register_preprocessing_run.py" \
    --assay-type "$assay_type" \
    --run-name "$run_name" \
    --description "$description" \
    --software-name "$software_name" \
    --software-version "$software_version" \
    --git-commit "$GIT_COMMIT" \
    --created-by "$CREATED_BY" \
    --params-json "$PARAMS_JSON" \
    $IS_RELEASE_FLAG \
    --release-label "$RELEASE_LABEL"
}

run_analysis_common() {
  local assay_type="$1"
  local preprocess_id="$2"

  python "$PROJECT_ROOT/analysis/run_analysis.py" \
    --assay-type "$assay_type" \
    --preprocess-id "$preprocess_id" \
    --output-root "$ANALYSIS_OUTPUT_ROOT" \
    --missing-group-cols "${MISSING_GROUP_COLS[@]}" \
    --missing-min-prop "$MISSING_MIN_PROP" \
    --missing-min-group-n "$MISSING_MIN_GROUP_N" \
    --missing-require-all-groups \
    --imputer "$IMPUTER" \
    --knn-k "$KNN_K" \
    --two-step-noise-scale "$TWO_STEP_NOISE_SCALE" \
    --two-step-nan-threshold "$TWO_STEP_NAN_THRESHOLD" \
    --two-step-k "$TWO_STEP_K" \
    --two-step-random-state "$TWO_STEP_RANDOM_STATE" \
    --label-col-for-two-step "$LABEL_COL_FOR_TWO_STEP" \
    --global-factors "${GLOBAL_FACTORS[@]}" \
    --global-method "$GLOBAL_METHOD" \
    --top-heatmap-features "$TOP_HEATMAP_FEATURES"
}

run_analysis_protein() {
  local preprocess_id="$1"

  python "$PROJECT_ROOT/analysis/run_analysis.py" \
    --assay-type P \
    --preprocess-id "$preprocess_id" \
    --output-root "$ANALYSIS_OUTPUT_ROOT" \
    --missing-group-cols "${MISSING_GROUP_COLS[@]}" \
    --missing-min-prop "$MISSING_MIN_PROP" \
    --missing-min-group-n "$MISSING_MIN_GROUP_N" \
    --missing-require-all-groups \
    --protein-min-peptides "$PROTEIN_MIN_PEPTIDES" \
    --protein-peptide-rule "$PROTEIN_PEPTIDE_RULE" \
    --imputer "$IMPUTER" \
    --knn-k "$KNN_K" \
    --two-step-noise-scale "$TWO_STEP_NOISE_SCALE" \
    --two-step-nan-threshold "$TWO_STEP_NAN_THRESHOLD" \
    --two-step-k "$TWO_STEP_K" \
    --two-step-random-state "$TWO_STEP_RANDOM_STATE" \
    --label-col-for-two-step "$LABEL_COL_FOR_TWO_STEP" \
    --global-factors "${GLOBAL_FACTORS[@]}" \
    --global-method "$GLOBAL_METHOD" \
    --top-heatmap-features "$TOP_HEATMAP_FEATURES"
}

###############################################################################
# Sanity checks
###############################################################################
require_cmd python
require_cmd psql
require_cmd dropdb
require_cmd createdb
require_cmd make

[[ -f "$PROJECT_ROOT/Makefile" ]] || { echo "ERROR: Makefile not found under PROJECT_ROOT" >&2; exit 1; }

if [[ ! -d "$VENV_DIR" ]]; then
  echo "==> No virtualenv found at $VENV_DIR, creating one and installing requirements"
  python3 -m venv "$VENV_DIR"
  "$VENV_DIR/bin/pip" install --upgrade pip >/dev/null
  "$VENV_DIR/bin/pip" install -r "$PROJECT_ROOT/requirements.txt"
fi

for f in \
  "$LIPID_METADATA" "$PROTEOMICS_METADATA" \
  "$LP_INPUT" "$LN_INPUT" "$MP_INPUT" "$MN_INPUT" "$P_INPUT" "$T_INPUT"; do
  [[ -e "$f" ]] || { echo "ERROR: required input not found: $f" >&2; exit 1; }
done

###############################################################################
# Environment setup
###############################################################################
cd "$PROJECT_ROOT"
source "$VENV_DIR/bin/activate"
export DATABASE_URL
export PYTHONPATH="$PROJECT_ROOT${PYTHONPATH:+:$PYTHONPATH}"

mkdir -p "$PROJECT_ROOT/out"

###############################################################################
# Reset database and recreate schema/views
###############################################################################
reset_database

echo
echo "==> Creating schema and views"
make schema
make views

###############################################################################
# Load sample manifest
###############################################################################
echo
echo "==> Loading sample manifest"
python "$PROJECT_ROOT/scripts/load_samples.py" \
  --lipid-metadata "$LIPID_METADATA" \
  --proteomics-metadata "$PROTEOMICS_METADATA" \
  --output-csv "$PROJECT_ROOT/out/resolved_sample_manifest.csv"

###############################################################################
# Register preprocessing runs and capture preprocess IDs
###############################################################################
echo
echo "==> Registering preprocessing runs"
LP_PREPROCESS_ID="$(register_preprocess LP "$LP_RUN_NAME" "$LP_DESCRIPTION" "$LP_SOFTWARE_NAME" "$LP_SOFTWARE_VERSION")"
LN_PREPROCESS_ID="$(register_preprocess LN "$LN_RUN_NAME" "$LN_DESCRIPTION" "$LN_SOFTWARE_NAME" "$LN_SOFTWARE_VERSION")"
MP_PREPROCESS_ID="$(register_preprocess MP "$MP_RUN_NAME" "$MP_DESCRIPTION" "$MP_SOFTWARE_NAME" "$MP_SOFTWARE_VERSION")"
MN_PREPROCESS_ID="$(register_preprocess MN "$MN_RUN_NAME" "$MN_DESCRIPTION" "$MN_SOFTWARE_NAME" "$MN_SOFTWARE_VERSION")"
P_PREPROCESS_ID="$(register_preprocess P "$P_RUN_NAME" "$P_DESCRIPTION" "$P_SOFTWARE_NAME" "$P_SOFTWARE_VERSION")"
T_PREPROCESS_ID="$(register_preprocess T "$T_RUN_NAME" "$T_DESCRIPTION" "$T_SOFTWARE_NAME" "$T_SOFTWARE_VERSION")"

cat <<EOF
Registered preprocess IDs:
  LP=$LP_PREPROCESS_ID
  LN=$LN_PREPROCESS_ID
  MP=$MP_PREPROCESS_ID
  MN=$MN_PREPROCESS_ID
  P=$P_PREPROCESS_ID
  T=$T_PREPROCESS_ID
EOF

###############################################################################
# Load assay tables
###############################################################################
echo
echo "==> Loading assay data into PostgreSQL"
python "$PROJECT_ROOT/scripts/load_assay_from_peaklist.py" --assay-type LP --preprocess-id "$LP_PREPROCESS_ID" --input "$LP_INPUT"
python "$PROJECT_ROOT/scripts/load_assay_from_peaklist.py" --assay-type LN --preprocess-id "$LN_PREPROCESS_ID" --input "$LN_INPUT"
python "$PROJECT_ROOT/scripts/load_assay_from_peaklist.py" --assay-type MP --preprocess-id "$MP_PREPROCESS_ID" --input "$MP_INPUT"
python "$PROJECT_ROOT/scripts/load_assay_from_peaklist.py" --assay-type MN --preprocess-id "$MN_PREPROCESS_ID" --input "$MN_INPUT"
python "$PROJECT_ROOT/scripts/load_assay_from_peaklist.py" --assay-type P  --preprocess-id "$P_PREPROCESS_ID"  --input "$P_INPUT"
python "$PROJECT_ROOT/scripts/load_transcript_featurecounts.py" --preprocess-id "$T_PREPROCESS_ID" --input "$T_INPUT"

###############################################################################
# Quick sanity summary
###############################################################################
echo
echo "==> Database summary"
python "$PROJECT_ROOT/analysis/summarize_db.py"

###############################################################################
# Run per-assay analysis
###############################################################################
echo
echo "==> Running per-assay analyses"
run_analysis_common LP "$LP_PREPROCESS_ID"
run_analysis_common LN "$LN_PREPROCESS_ID"
run_analysis_common MP "$MP_PREPROCESS_ID"
run_analysis_common MN "$MN_PREPROCESS_ID"
run_analysis_protein "$P_PREPROCESS_ID"
run_analysis_common T "$T_PREPROCESS_ID"

LP_ANALYSIS_DIR="$(analysis_dir_for_run LP "$LP_PREPROCESS_ID" "$LP_RUN_NAME" "$RELEASE_LABEL")"
LN_ANALYSIS_DIR="$(analysis_dir_for_run LN "$LN_PREPROCESS_ID" "$LN_RUN_NAME" "$RELEASE_LABEL")"
MP_ANALYSIS_DIR="$(analysis_dir_for_run MP "$MP_PREPROCESS_ID" "$MP_RUN_NAME" "$RELEASE_LABEL")"
MN_ANALYSIS_DIR="$(analysis_dir_for_run MN "$MN_PREPROCESS_ID" "$MN_RUN_NAME" "$RELEASE_LABEL")"
P_ANALYSIS_DIR="$(analysis_dir_for_run P "$P_PREPROCESS_ID" "$P_RUN_NAME" "$RELEASE_LABEL")"
T_ANALYSIS_DIR="$(analysis_dir_for_run T "$T_PREPROCESS_ID" "$T_RUN_NAME" "$RELEASE_LABEL")"

###############################################################################
# Run multi-assay network/module analysis
###############################################################################
NETWORK_ASSAYS_SLUG="$(IFS=_; echo "${NETWORK_ASSAYS[*]}" | sed 's/_/__/g')"
NETWORK_EXTRA_ARGS=()
NETWORK_DIR_SUFFIX=""
if [[ "${NETWORK_COLLAPSE_ISOTOPOLOGUES:-false}" == "true" ]]; then
  NETWORK_EXTRA_ARGS+=(--collapse-isotopologues)
  NETWORK_DIR_SUFFIX="_deiso"
fi

for GROUP_BY in "${NETWORK_GROUP_BYS[@]}"; do
  echo
  echo "==> Running multi-assay network/module analysis for group_by=$GROUP_BY"

  NETWORK_DIR="$P_ANALYSIS_DIR/stats/network_analysis/${NETWORK_ASSAYS_SLUG}_${GROUP_BY}_${NETWORK_ADJACENCY}_top${NETWORK_TOP_K}${NETWORK_DIR_SUFFIX}"

  python "$PROJECT_ROOT/analysis/network_analysis.py" \
    --assay "${NETWORK_ASSAYS[@]}" \
    --global-differential-analysis \
      "$P_ANALYSIS_DIR/stats/global_differential_${GROUP_BY}.csv" \
      "$MP_ANALYSIS_DIR/stats/global_differential_${GROUP_BY}.csv" \
      "$MN_ANALYSIS_DIR/stats/global_differential_${GROUP_BY}.csv" \
      "$LP_ANALYSIS_DIR/stats/global_differential_${GROUP_BY}.csv" \
      "$LN_ANALYSIS_DIR/stats/global_differential_${GROUP_BY}.csv" \
    --top-k "$NETWORK_TOP_K" \
    --group-by "$GROUP_BY" \
    --adjacency "$NETWORK_ADJACENCY" \
    --module-target-size "$NETWORK_MODULE_TARGET_SIZE" \
    --module-min-size "$NETWORK_MODULE_MIN_SIZE" \
    --module-score-method "$NETWORK_MODULE_SCORE_METHOD" \
    --module-test-factors "${NETWORK_MODULE_TEST_FACTORS[@]}" \
    --module-test-method "$NETWORK_MODULE_TEST_METHOD" \
    --output-dir "$NETWORK_DIR" \
    ${NETWORK_EXTRA_ARGS[@]+"${NETWORK_EXTRA_ARGS[@]}"}

  if [[ "$NETWORK_ADJACENCY" == "spearman" && "${NETWORK_N_PERMUTATIONS:-0}" -gt 0 ]]; then
    echo
    echo "==> Permutation null for group_by=$GROUP_BY ($NETWORK_N_PERMUTATIONS permutations)"
    python "$PROJECT_ROOT/analysis/permutation_null.py" \
      --network-dir "$NETWORK_DIR" \
      --n-permutations "$NETWORK_N_PERMUTATIONS"
  fi

  echo
  echo "==> Exporting top modules for group_by=$GROUP_BY"
  python "$PROJECT_ROOT/analysis/export_top_modules.py" \
    --network-dir "$NETWORK_DIR" \
    --factor "$GROUP_BY" \
    --top-n "${NETWORK_TOP_MODULES:-10}" \
    --max-jaccard "${NETWORK_MAX_JACCARD:-0.25}"
done

echo
echo "==> Pipeline complete"
echo "Per-assay outputs: $ANALYSIS_OUTPUT_ROOT"
echo "Network/module outputs are written under the first assay run's stats/network_analysis/ directory."
