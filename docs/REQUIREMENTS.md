# Requirements → where they are met

Every item of the brief ([`ASSIGNMENT.md`](ASSIGNMENT.md)), with the file that answers it. Option chosen: **7, ABSA**.

## ABSA goals and challenges (option 7)

| Brief | Where |
|---|---|
| Extract aspect terms | `TokenTagger` in `models/advanced.py` (BIO, optional CRF in `models/crf.py`); baselines in `models/baseline.py` |
| Sentiment per aspect | `AspectClassifier` (sentence-pair input), `JointABSA` (one encoder for both tasks) |
| Implicit aspects | `acsa` task in `src/training.py`: (sentence, category) → none / negative / neutral / positive |
| Aggregate over many reviews + dashboard | `src/inference.py::aggregate`, "Analyse many reviews" tab of `app.py` |
| Multiple aspects per sentence, aspect-sentiment dependency | pair input vs aspect-blind ablation, mixed-opinion subset analysis (report §4.3) |
| Negation and modifier scope | negation error category, negation augmentation experiment (report §4.3, §5) |
| Metrics: extraction F1, aspect-sentiment F1, end to end | `src/evaluation.py`; tables in `results/tables.md` |

## Deliverables

| Brief | Where |
|---|---|
| Repository with the required README sections | `README.md`: the brief's sections in its order (Overview, Installation, Dataset, Model Architecture with hyperparameter tuning, Training with `python train.py --config`, Evaluation with metrics and analysis, Demo, Docker, Project Structure, Future Work, References), then team notes |
| Required folder structure | all paths present: `data/{raw,processed,scripts}`, `models/{baseline,advanced,utils}.py`, `src/{preprocessing,training,evaluation,inference}.py`, `notebooks/{exploration,analysis}.ipynb`, `configs/config.yaml`, `tests/test_model.py`, `app.py`, `Dockerfile`, `requirements.txt`, `report.pdf` |
| Demo: text box / file upload | `app.py`, tabs 1 and 2 (.txt / .csv upload) |
| Demo: real-time prediction, visualisation | highlighted aspects, confidence bars, occlusion word importance |
| Demo: example inputs, error handling, inference time + model size | example selector; empty / too long / malformed upload messages; metrics row |
| Report 5–10 pages, all sections | `report.pdf` (source `report/report.html`, rebuilt by `make report`) |
| ≥ 10 papers | 17 references |
| ≥ 3 ablations, significance tests | 10 ablations, 3 seeds, sentence-level paired bootstrap |
| Error analysis ≥ 2 pages, 100+ errors | every test error of both encoders categorised: 616 polarity, 698 extraction (`scripts/error_analysis.py`) |
| GPU / scale | RoBERTa-base suite + LLM baseline on Colab (`notebooks/colab_train.ipynb`), results in `results/runs/roberta-base`, `results/runs/llm` |
| Docstrings, comments, type hints | every module; comments explain *why* |
| Tests | `tests/test_model.py`, run by CI (`.github/workflows/tests.yml`) |
| Docker | `Dockerfile` (CPU PyTorch, health check) |
| Video 10–15 min (to record and email) | 13.5-min silent cut with animated scenes and demo clips (`make video`), two-speaker script `report/video_script.pdf` / `report/VIDEO_SCRIPT.md`, slides `report/slides.pdf` |
| Hyperparameter tuning | dev-set grid `scripts/tune.py`, results `results/tuning_roberta-base.md` |

## Prohibited practices, and how we respect them

* No model implementation is copied: the taggers, classifiers, joint model and CRF are written here on top of
  `transformers` encoders (allowed: "pre-trained models as starting points").
* No commercial API: the LLM baseline runs an open model locally (Hugging Face) and is only a comparison point.
* All papers and the dataset are cited (report references, README).
