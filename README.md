# Multi-Agent Enterprise Workflow Orchestrator

CN7050 coursework prototype: five agents coordinated by LangGraph, a Random Forest release-slip classifier, optional local Ollama LLM, and a Streamlit UI.

## Dataset
Hugging Face: https://huggingface.co/datasets/ma-pmo/jira-release-slip
Configuration: `k14`; supplied `train` and `test` splits. The dataset exposes a binary `slipped` target and numeric release/task features. The app streams bounded samples only using `streaming=True`; it does not request a full dataset download. Network transfer and temporary cache are still possible. Dataset schema details: https://huggingface.co/datasets/ma-pmo/jira-release-slip/viewer

## Random Forest
The Risk Analysis Agent trains `RandomForestClassifier` on the streamed train split and evaluates on the separate test split. It uses `slipped` as target, median-imputes numeric predictors, and excludes IDs, outcome fields, split metadata and alternative model scores. It reports accuracy, precision, recall, F1, ROC-AUC, confusion matrix and feature importance. The risk band summarises predicted slip rate in the sampled test cohort, not an individual issue prediction. Increase sample sizes if both classes are not present.

## Setup (macOS)
```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
cp .env.example .env
streamlit run app.py
```

Optional free local LLM: install Ollama from https://ollama.com/, then run `ollama pull qwen2.5:3b` and `ollama serve`. If unavailable, agents use fallback text; no paid API is used.

## Academic integrity / limitations
Record actual metrics from your own run; do not invent results. Inspect the dataset card and cite Montgomery, Lüders and Maalej (2022) and the dataset authors/provenance as directed by its card. The workflow simulates recommendations only; it does not execute real Jira, Slack or GitHub actions. LLM outputs are suggestions and require human review. Check the dataset licence and attribution requirements before submission.
