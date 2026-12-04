.PHONY: setup schema views reset_views pipeline lint

VENV_DIR := .venv

setup:
	python3 -m venv $(VENV_DIR)
	$(VENV_DIR)/bin/pip install --upgrade pip
	$(VENV_DIR)/bin/pip install -r requirements.txt
	[ -f .env ] || cp .env.example .env
	[ -f config/pipeline.env ] || cp config/pipeline.env.example config/pipeline.env
	@echo
	@echo "Setup complete. Edit .env and config/pipeline.env, then run:"
	@echo "  ./batdb_one_click_reset_load_analyze.sh"

schema:
	psql "$${DATABASE_URL}" -f sql/001_schema.sql

views:
	psql "$${DATABASE_URL}" -f sql/002_views.sql

reset_views:
	psql "$${DATABASE_URL}" -f sql/002_views.sql

pipeline:
	./batdb_one_click_reset_load_analyze.sh

lint:
	$(VENV_DIR)/bin/ruff check .
