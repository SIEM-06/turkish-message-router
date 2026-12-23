.PHONY: install data ablation train evaluate massive all test lint serve slides clean

PY ?= python

install:          ## editable install with dev tools
	$(PY) -m pip install -e ".[dev]"

data:             ## raw message files -> CSVs + near-duplicate report
	$(PY) scripts/build_dataset.py

ablation:         ## compare training data and model variants on the dev split
	message-router ablation

train:            ## fit the configuration selected by the ablation, pick the threshold
	message-router train --from-ablation reports/ablation.json

evaluate:         ## blind-test metrics, figures, error analysis
	message-router evaluate

massive:          ## real-data check on MASSIVE tr-TR (downloads 40 MB)
	$(PY) scripts/benchmark_massive.py

all: data ablation train evaluate   ## full pipeline: regenerates everything under reports/

test:
	pytest -q

lint:
	ruff check .

serve:            ## API + web UI on http://127.0.0.1:8000
	message-router serve

slides:           ## rebuild docs/slides/slides.pptx and slides.pdf (needs LibreOffice)
	$(PY) scripts/build_slides.py

clean:
	rm -rf models .pytest_cache .ruff_cache docs/slides/_render
