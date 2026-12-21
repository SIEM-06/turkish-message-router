.PHONY: install data ablation train evaluate all test lint serve slides clean

PY ?= python

install:          ## editable install with dev tools
	$(PY) -m pip install -e ".[dev]"

data:             ## raw message files -> CSVs + near-duplicate report
	$(PY) scripts/build_dataset.py

ablation:         ## cross-validate all preprocessing / classifier variants
	message-router ablation

train:            ## fit the configuration selected by the ablation, pick the threshold
	message-router train --from-ablation reports/ablation.json

evaluate:         ## held-out test metrics, figures, error analysis
	message-router evaluate
	$(PY) scripts/calibration_check.py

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
