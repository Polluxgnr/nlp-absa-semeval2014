# One command per step. Windows without make: run the commands shown after each target.
PY ?= python

.PHONY: install data baselines experiments gpu tune large tables errors test lint demo docker report video clean

install:      ## pinned dependencies
	$(PY) -m pip install -r requirements.txt

data:         ## SemEval XML -> data/processed/*.jsonl
	$(PY) data/scripts/download.py
	$(PY) -m src.preprocessing

baselines:    ## non-neural baselines, both domains
	$(PY) -m scripts.run_baselines

experiments:  ## full fine-tuning suite on CPU (ELECTRA-small); finished runs are skipped
	$(PY) -m scripts.run_experiments --profile local

gpu:          ## RoBERTa-base suite (GPU; on Colab use notebooks/colab_train.ipynb)
	$(PY) -m scripts.run_experiments --profile colab

tune:         ## dev-set hyperparameter grid for RoBERTa-base (GPU)
	$(PY) -m scripts.tune --profile colab

large:        ## RoBERTa-large main runs (GPU)
	$(PY) -m scripts.run_experiments --profile large

tables:       ## results/tables*.md and results/summary*.json for every encoder present
	$(PY) -m scripts.make_tables
	-$(PY) -m scripts.make_tables --tag roberta-base
	-$(PY) -m scripts.make_tables --tag roberta-large

errors:       ## error analysis of the main runs
	$(PY) -m scripts.error_analysis --run results/runs/electra-small/atsc_laptops_pair
	$(PY) -m scripts.error_analysis --run results/runs/electra-small/atsc_restaurants_pair
	$(PY) -m scripts.error_analysis --run results/runs/electra-small/ate_laptops --ate
	$(PY) -m scripts.error_analysis --run results/runs/electra-small/ate_restaurants --ate

lint:
	ruff check .

test: lint    ## lint + unit tests
	$(PY) -m pytest -q

demo:
	streamlit run app.py

docker:
	docker build -t nlp-project . && docker run -p 8501:8501 nlp-project

report:       ## figures + report.pdf + report/slides.pdf from the current results
	$(PY) -m report.build_report

video: report ## video/: slides, code cards, figures, recorded demo clips, editing page, shots and a silent rough cut
	$(PY) -m scripts.make_video_assets
	$(PY) -m scripts.video_plan
	$(PY) -m scripts.rough_cut

clean:
	rm -rf .pytest_cache .ruff_cache results/cache **/__pycache__
