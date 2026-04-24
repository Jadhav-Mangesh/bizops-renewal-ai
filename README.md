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
│   ├── pipeline.py          # End-to-End Execution Flow
│   └── utils.py             # Shared Utilities
├── data/
│   ├── raw/                 # Input CSVs and Text Files
│   └── processed/           # Audited Datasets
└── outputs/
    └── final_risk_scores.csv # Master Analytical Dataset
```

## 🛠️ Installation & Setup

1. **Install Dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Configure Environment:**
   Create a `.env` file in the root directory. The project uses **Azure OpenAI** for strategic risk summaries:
   ```text
   AZURE_OPENAI_CHAT_DEPLOYMENT_NAME=your-deployment-name
   AZURE_OPENAI_API_KEY=your-api-key
   AZURE_OPENAI_ENDPOINT=https://your-resource.openai.azure.com/
   AZURE_OPENAI_API_VERSION=2024-02-15-preview
   ```
   *Note: If these variables are missing, the project will gracefully fallback to local mock summaries.*


3. **Run the Data Pipeline:**
   Before launching the UI, generate the latest risk scores:
   ```bash
   python -m src.pipeline
   ```

4. **Launch the Dashboard:**
   ```bash
   streamlit run app.py
   ```

5. **Deployment:**
   This project is ready for **Streamlit Cloud** or **GitHub Pages** (via container):
   - **Streamlit Cloud:** Connect this repo, and add the variables from `.env` into the **Advanced Settings > Secrets** section of your Streamlit app.
   - **Data Persistence:** Ensure `outputs/final_risk_scores.csv` is committed if you want the dashboard to show data immediately upon launch.

## 💡 Engineering Highlights
- **Explainability First:** Every risk score is accompanied by human-readable justifications (e.g., "Usage down 22%", "Renewal within 30 days").
- **Research-Backed:** Includes complete Jupyter notebooks that document the data validation and feature research process.
- **BizOps Ready:** Specifically designed for revenue teams with clear KPI cards and ARR-weighted ranking.

---
*Developed for the Applied AI Engineer Take-Home Assignment.*
