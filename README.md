# 🛡️ Renewal Intelligence Engine

A production-grade intelligence layer for Customer Success and BizOps teams to predict, prioritize, and prevent renewal churn through multi-modal signal analysis.

## 🚀 The Solution
This project transforms disparate data sources—usage metrics, support escalations, qualitative CSM notes, and product changelogs—into an actionable **Risk Priority Score**. It specifically targets the "hidden" signals that traditional rule-based systems often miss, such as technical debt exposure from deprecated SDKs.

## ✨ Key Features
- **Multi-Modal Data Ingestion:** Reconciles structured CSVs with unstructured text assets.
- **Fuzzy Entity Reconciliation:** Links messy account references in CSM notes to canonical IDs using fuzzy logic.
- **Explainable Risk Scoring:** A transparent weighted engine (0-100) that generates the "Top 3 Reasons" for every risk flag.
- **Revenue-Weighted Prioritization:** Automatically calculates `Priority Impact` ($Risk \times ARR$) to help leadership focus on high-value accounts.
- **Strategic Changelog Detection:** Flags accounts exposed to the **SDK v3 Sunset** risk mentioned in the product changelog.
- **AI-Powered Drilldown:** Uses HuggingFace LLM (Llama 3.1 / Mistral 7B) to generate dynamic, data-driven risk summaries and next-best-action recommendations per account.
- **Premium Dashboard:** A high-fidelity Streamlit interface for executive decision support.

## 📂 Project Structure
```text
renewal-intelligence/
├── app.py                   # Premium Streamlit Dashboard
├── notebooks/
│   ├── 01_data_validation.ipynb    # Schema & Data Quality Audit
│   └── 02_matching_features.ipynb  # Feature Engineering Research
├── src/
│   ├── loader.py            # Modular Data Loading
│   ├── matcher.py           # Fuzzy Entity Reconciliation
│   ├── feature_engineering.py # Predictive Signal Generation
│   ├── risk_engine.py       # Explainable Scoring Logic
│   ├── llm_engine.py        # HuggingFace LLM Integration (retry + cache)
│   ├── pipeline.py          # End-to-End Execution Flow
│   └── utils.py             # Shared Utilities
├── data/
│   ├── raw/                 # Input CSVs and Text Files
│   └── processed/           # Audited Datasets
└── outputs/
    └── final_risk_scores.csv # Master Analytical Dataset
```

## 🛠️ Local Setup

### 1. Create a virtual environment & install dependencies
```bash
python -m venv venv
.\venv\Scripts\activate      # Windows
# source venv/bin/activate   # macOS/Linux
pip install -r requirements.txt
```

### 2. Configure environment variables
```bash
cp .env.example .env
```
Edit `.env` and add your HuggingFace API key:
```text
HF_API_KEY=hf_your_real_key_here
```
> Get a free key at [huggingface.co/settings/tokens](https://huggingface.co/settings/tokens)
>
> **If the key is missing, the app still runs** — AI features gracefully fall back to rule-based summaries.

### 3. Run the data pipeline
```bash
python -m src.pipeline
```

### 4. Launch the dashboard
```bash
streamlit run app.py
```
Open [http://localhost:8501](http://localhost:8501)

---

## ☁️ Deployment (Streamlit Community Cloud)

> **Recommended for demos** — free, instant HTTPS, no config needed.

1. Push this repo to GitHub (`.env` is git-ignored — your key stays safe).
2. Go to [share.streamlit.io](https://share.streamlit.io) and click **New app**.
3. Select your repo → branch → `app.py`.
4. Under **Advanced settings → Secrets**, add:
   ```toml
   HF_API_KEY = "hf_your_real_key_here"
   ```
5. Click **Deploy**. You'll get a live HTTPS URL in ~60 seconds:
   ```
   https://your-app-name.streamlit.app
   ```

> **Note:** `outputs/final_risk_scores.csv` is committed so the dashboard loads data immediately on cloud without running the pipeline.

---

## 💡 Engineering Highlights
- **Explainability First:** Every risk score is accompanied by human-readable justifications (e.g., "Usage down 22%", "Renewal within 30 days").
- **Dynamic AI Prompts:** `build_prompt()` injects real account signals (tickets, NPS, churn flags, verbatim feedback) into the LLM — output changes per account.
- **Production-Ready LLM Client:** Retry logic (3 attempts, 2s back-off), `lru_cache` for repeat queries, and graceful fallback on API failure.
- **Research-Backed:** Includes complete Jupyter notebooks that document the data validation and feature research process.
- **BizOps Ready:** Specifically designed for revenue teams with clear KPI cards and ARR-weighted ranking.

---
*Developed for the Applied AI Engineer Take-Home Assignment.*
