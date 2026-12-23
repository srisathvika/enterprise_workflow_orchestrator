
# 🚀 Multi-Agent Enterprise Workflow Orchestrator

An AI-powered enterprise workflow orchestration system that combines **multi-agent collaboration, machine learning and Large Language Models (LLMs)** to analyse project risks, support resource allocation and generate actionable workflow recommendations.

Built with **Python, LangGraph, Scikit-learn, Hugging Face Datasets, Ollama and Streamlit**, the application coordinates five specialised agents through a shared workflow to support project planning, release-risk analysis and decision-making.

## ✨ Key Features

- **Multi-Agent Architecture:** Five specialised agents collaborate through a central LangGraph workflow.
- **AI-Powered Risk Analysis:** Random Forest classification predicts the likelihood of project release delays.
- **LLM Integration:** Optional local Ollama integration for language-model-assisted workflow interactions.
- **Automated Workflow Orchestration:** LangGraph manages agent execution, shared state and communication between workflow stages.
- **Capacity and Resource Allocation:** Supports analysis of project workload and resource allocation considerations.
- **Decision Support:** Generates structured recommendations and consolidated project insights.
- **Dataset Streaming:** Processes bounded samples from Hugging Face without intentionally downloading the complete dataset.
- **Interactive Dashboard:** Streamlit provides an interface for exploring project risks, agent outputs and recommendations.
- **Local LLM Execution:** Supports Qwen 2.5 3B through Ollama without requiring a paid LLM API.

## 🏗️ System Architecture

```mermaid
flowchart TD
    A[User Request] --> B[LangGraph Orchestrator]
    B --> C[Request Understanding Agent]
    C --> D[Risk Analysis Agent]
    D --> E[Capacity and Allocation Agent]
    E --> F[Execution and Communication Agent]
    F --> G[Enterprise Coordination and Synthesis Agent]
    G --> H[Consolidated Workflow Insights]
    H --> I[Streamlit Dashboard]
    
    D --> J[Random Forest Classifier]
    J --> K[Release Slip Risk Prediction]
    
    C -. Optional LLM .-> L[Local Ollama - Qwen 2.5 3B]
    E -. Optional LLM .-> L
    F -. Optional LLM .-> L
    G -. Optional LLM .-> L
```

## 🤖 Multi-Agent Workflow

The application uses five specialised agents coordinated by LangGraph.

| Agent | Responsibility |
|---|---|
| **1. Request Understanding Agent** | Interprets incoming workflow requests and identifies relevant project information and requirements. |
| **2. Risk Analysis Agent** | Uses a Random Forest classifier to analyse project and task features and estimate release-slip risk. |
| **3. Capacity and Allocation Agent** | Examines workload and resource-allocation information to support capacity planning. |
| **4. Execution and Communication Agent** | Organises workflow recommendations and prepares structured execution and communication outputs. |
| **5. Enterprise Coordination and Synthesis Agent** | Consolidates outputs from previous agents into an overall enterprise workflow summary. |

LangGraph acts as the orchestration layer, coordinating execution and passing structured information between agents through shared workflow state.

## 🧠 Machine Learning – Release Slip Prediction

The Risk Analysis Agent uses a Scikit-learn `RandomForestClassifier` to estimate the likelihood of a project release slipping.

### Dataset

The model uses the [Jira Release Slip Dataset](https://huggingface.co/datasets/ma-pmo/jira-release-slip) from Hugging Face.

- Dataset configuration: `k14`
- Dataset splits: `train` and `test`
- Target variable: `slipped`
- Data access: Hugging Face streaming

The application uses bounded samples from the dataset rather than requesting a complete dataset download. Network transfer and temporary caching may still occur.

### Data Processing

The modelling pipeline:

1. Streams records from the training and test splits.
2. Identifies the target variable and numeric predictors.
3. Excludes identifiers, outcome fields, split metadata and alternative model scores.
4. Applies median imputation to numeric predictors.
5. Trains the Random Forest classifier using the training sample.
6. Evaluates predictions on a separate test sample.

### Model Evaluation

The Risk Analysis Agent reports:

- Accuracy
- Precision
- Recall
- F1-score
- ROC-AUC
- Confusion matrix
- Feature importance

The application also displays risk-band summaries based on the predicted slip rate within the sampled test cohort.

**Important:** The risk-band summary represents the sampled test cohort, not an individual task's prediction. Actual performance depends on the selected dataset sample and model run. Results should be generated and reported from the actual execution.

## 🦙 Local LLM Integration

The application supports optional local LLM integration through [Ollama](https://ollama.com/).

**Supported model:**
- Qwen 2.5 3B

The local LLM can support language-model-assisted workflow interactions and generation of structured natural-language outputs.

The application can also use fallback text when Ollama is unavailable. A paid external LLM API is not required.

## 🛠️ Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Agent Orchestration | LangGraph |
| Machine Learning | Scikit-learn, Random Forest |
| Large Language Models | Ollama, Qwen 2.5 3B |
| Dataset Processing | Hugging Face Datasets |
| Data Processing | Pandas, NumPy |
| User Interface | Streamlit |
| Workflow State Management | LangGraph StateGraph |
| Version Control | Git, GitHub |

## 🚀 Installation and Setup

### Prerequisites

- Python 3.10 or higher
- pip
- Internet connection for Hugging Face dataset streaming
- Ollama (optional, for local LLM functionality)

### 1. Clone the repository

```bash
git clone https://github.com/srisathvika/multi-agent-enterprise-workflow-orchestrator.git

cd multi-agent-enterprise-workflow-orchestrator
```

### 2. Create a virtual environment

**macOS / Linux**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

**Windows**

```powershell
python -m venv .venv
.venv\Scripts\activate
```

### 3. Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Configure environment variables

Create a local environment file:

```bash
cp .env.example .env
```

Update configuration values if required by your local setup. Keep API keys and other secrets out of Git.

### 5. Launch the application

```bash
streamlit run app.py
```

Open the local URL displayed in the terminal, usually:

```text
http://localhost:8501
```

## 🦙 Optional: Set Up Ollama

To enable local LLM functionality, install Ollama from:

https://ollama.com/

Pull the supported model:

```bash
ollama pull qwen2.5:3b
```

Start the Ollama service:

```bash
ollama serve
```

The application can use its fallback behaviour when Ollama is unavailable.

## 📊 Dataset and Configuration

**Dataset:** [Jira Release Slip – Hugging Face](https://huggingface.co/datasets/ma-pmo/jira-release-slip)

**Dataset configuration:** `k14`

The model uses a binary `slipped` target to predict whether a project release is likely to slip.

The application works with bounded streaming samples. Training and test sample sizes can be adjusted to support experimentation.

Ensure that both target classes are represented in the training sample before fitting the classifier.

## 🔍 Responsible Use and Limitations

- Model predictions are estimates and should support, not replace, human project-management decisions.
- The predicted slip rate for a test cohort should not be interpreted as an individual task's risk.
- Dataset sampling and class distribution can affect evaluation results.
- LLM-generated recommendations may contain errors and require human review.
- The system simulates enterprise workflow recommendations; it does not execute real Jira, Slack or GitHub actions.
- No suggested action should be treated as completed unless it has been independently performed and verified.
- Dataset licence and attribution requirements should be respected.

## 🔮 Future Improvements

- Integrate retrieval-augmented generation (RAG) for access to enterprise project knowledge.
- Introduce more advanced LLM-based agent reasoning and tool calling.
- Develop agent evaluation and workflow observability.
- Improve model performance through additional feature engineering and experimentation.
- Introduce historical project context for more informed risk analysis.
- Explore integrations with Jira, Slack and GitHub.
- Add human approval workflows for recommendations and execution decisions.

## 👩‍💻 Author

**Sri Sathvika Mudari**

MSc Artificial Intelligence | AI Engineering

[GitHub](https://github.com/srisathvika) · [LinkedIn](https://linkedin.com/in/srisathvika-mudari)

---

⭐ If you find this project interesting, feel free to explore the repository.
