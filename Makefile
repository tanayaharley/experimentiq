PY := .venv/bin/python
export PYTHONPATH := src

setup:     ## create .venv and install pinned dependencies
	python3 -m venv .venv && $(PY) -m pip install -q -r requirements.lock

data:      ## download the Hillstrom experiment (4 MB) and verify its checksum
	$(PY) -c "from experimentiq.data import download_hillstrom; print(download_hillstrom().name)"

analyze:   ## run the planned analysis, write results and the decision memo
	$(PY) -m experimentiq.hillstrom

validate:  ## simulate known truths (about 2 minutes, needs the data)
	$(PY) -m experimentiq.validate

app:       ## dashboard at http://localhost:8501
	$(PY) -m streamlit run src/experimentiq/app.py --server.address localhost --server.headless true --browser.gatherUsageStats false

test:
	$(PY) -m pytest

lint:
	.venv/bin/ruff check src tests && .venv/bin/mypy

.PHONY: setup data analyze validate app test lint
