# Contributing to BATDB

## Development setup

```bash
git clone git@github.com:masonfaldet/bat-multiomics.git
cd bat-multiomics
make setup
```

`make setup` creates `.venv`, installs `requirements.txt`, and copies
`.env.example` -> `.env` and `config/pipeline.env.example` ->
`config/pipeline.env`. Set the database connection and data paths in these
files before running the pipeline.

For linting, install the development dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements-dev.txt
```

## Linting

CI runs `ruff` (pyflakes rules and syntax errors), a Python byte-compile
check, and a shell syntax check on every push and pull request. Run the same
checks locally before opening a pull request:

```bash
ruff check .
python -m compileall -q analysis scripts
bash -n batdb_one_click_reset_load_analyze.sh
```

## Making changes

- `sql/001_schema.sql` and `sql/002_views.sql` define the database schema.
  Update the affected loading and analysis scripts in the same change.
- Scripts under `scripts/` and `analysis/` are `argparse` entry points.
  Document new options in `README.md` and `analysis/README.md`.
- Do not commit data, database credentials, or machine-specific paths.
  `.env`, `config/pipeline.env`, `data/`, and `out/` are gitignored.

## Pull requests

1. Create a branch from `main`.
2. Keep commits focused.
3. Confirm the lint and compile checks pass locally.
4. Describe the change and which assay types or workflows were tested.
