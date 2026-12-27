# MediSentinel AI
### Healthcare Supply-Chain Intelligence & Crisis Simulation Platform

MediSentinel AI is an AI-powered healthcare supply-chain intelligence platform designed to help hospitals anticipate medicine shortages, reduce medicine wastage, recommend safe inventory redistribution, and prepare for unexpected supply-chain disruptions.

The platform uses simulated hospital inventory, medicine consumption, expiry, supplier, and transport data to generate explainable predictions and actionable recommendations.

## Problem Statement

Healthcare facilities can face medicine shortages, excess inventory, medicine expiry, and unexpected supply-chain disruptions.

Traditional inventory management may not identify these risks early enough or coordinate available resources between hospitals.

MediSentinel AI addresses these challenges through predictive analytics, safe redistribution planning, procurement recommendations, and crisis simulation.

## Key Features

### 1. Predictive Shortage Detection
- Calculates average daily medicine consumption.
- Estimates future medicine demand.
- Calculates days of inventory cover.
- Predicts potential stockout dates.
- Classifies shortage risk as CRITICAL, HIGH, MODERATE, or HEALTHY.

### 2. Medicine Expiry & FEFO Analysis
- Identifies expired and approaching-expiry batches.
- Implements First Expiry, First Out (FEFO) prioritization.
- Estimates potential medicine wastage.
- Identifies inventory at financial risk.

### 3. Safe Medicine Redistribution
- Identifies hospitals with medicine shortages.
- Finds hospitals with transferable surplus.
- Enforces donor safety-stock buffers.
- Considers medicine expiry and transport availability.
- Prioritizes urgent receiving hospitals.
- Generates explainable redistribution proposals.

### 4. Procurement Planning
- Calculates shortages remaining after feasible redistribution.
- Estimates required procurement quantities.
- Considers predicted demand, planning horizon, supplier lead times, and minimum order quantities.
- Avoids counting proposed transfers twice.

### 5. Crisis Simulation
Supports four types of simulated disruptions:

- Demand surge: Increased medicine consumption.
- Delivery disruption: Delayed supplier and transport deliveries.
- Medicine recall: Removes selected batches from simulated usable inventory.
- Combined crisis: Simulates multiple disruptions simultaneously.

The platform compares baseline and crisis scenarios to show how supply-chain conditions change.

### 6. Explainable AI Decision Support
- Explains why a medicine is at risk.
- Describes redistribution recommendations.
- Explains why certain hospitals cannot donate inventory.
- Identifies remaining shortages and procurement requirements.
- Generates an executive decision summary using calculated results.

The platform includes an offline template-based explanation system. Optional Gemini integration can be configured separately via `.env.example` (`GEMINI_API_KEY`).

### 7. Demo Readiness & Usability (Phase 5)
- Five predefined demo scenario presets with dynamic recall-batch resolution from loaded SQLite data (safe fallback when no matching batch exists).
- Non-destructive in-memory **Expired-Batch Demo Preview** toggle in Predictive Intelligence to demonstrate FEFO exclusion and `EXPIRED` badges without modifying `data/medisentinel.db`.
- Consistent semantic status badges across tables and charts.
- Dedicated **About / How It Works** tab summarizing workflow, methodology, limitations, and human-approval guardrails.

## System Workflow

1. Generate or load simulated hospital and medicine data.
2. Analyze historical medicine consumption.
3. Forecast demand and identify potential shortages.
4. Analyze expiry risks using FEFO.
5. Generate safe redistribution proposals.
6. Calculate remaining procurement requirements.
7. Simulate crisis scenarios.
8. Generate explainable decision summaries.

## Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core application logic |
| Streamlit | Interactive web dashboard |
| SQLite | Structured data storage |
| Pandas | Data processing and analysis |
| NumPy | Numerical calculations |
| Plotly | Interactive charts and visualizations |
| Pytest | Automated testing |
| Gemini API (optional) | Enhanced narrative explanations |

## Project Structure

```text
MediSentinel-AI/
│
├── app.py
├── requirements.txt
├── .env.example
├── README.md
│
├── data/
│   └── medisentinel.db
│
├── src/
│   ├── config.py
│   ├── db.py
│   ├── simulator.py
│   ├── forecasting.py
│   ├── stockout.py
│   ├── expiry.py
│   ├── redistribution.py
│   ├── procurement.py
│   ├── crisis_simulator.py
│   └── ai_explainer.py
│
├── ui/
│   ├── charts.py
│   └── demo_presets.py
│
└── tests/
    ├── test_simulator.py
    ├── test_forecasting.py
    ├── test_stockout.py
    ├── test_expiry.py
    ├── test_redistribution.py
    ├── test_procurement.py
    ├── test_crisis_simulator.py
    ├── test_ai_explainer.py
    ├── test_demo_presets.py
    ├── test_charts.py
    └── test_app_smoke.py
```

## Installation & Setup

### Prerequisites
- Python 3.10 or later
- Git
- Windows, macOS, or Linux

### 1. Clone the repository

```bash
git clone https://github.com/ishitharamesh176/MediSentinel-AI.git
cd MediSentinel-AI
```

### 2. Create a virtual environment

Windows:

```powershell
python -m venv .venv
.venv\Scripts\activate
```

macOS/Linux:

```bash
python -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure optional environment variables

Copy `.env.example` to `.env` (or export the variables in your shell) if you want to override defaults or enable optional Gemini narration:

- `GEMINI_API_KEY`: Optional API key for LLM-assisted narrative summaries (offline template explainer is used when unset or unavailable).
- `MEDISENTINEL_SIM_DATE`: Optional ISO simulation date (`YYYY-MM-DD`, defaults to `2026-12-09`).
- `MEDISENTINEL_RANDOM_SEED`: Optional integer seed for reproducible synthetic data (defaults to `42`).

### 5. Run the application

```bash
python -m streamlit run app.py
```

The dashboard should open in your browser at:

`http://localhost:8501`

## Project Phases & Progress

- **Phase 1 — Data Foundation:** Reproducible 7-table SQLite schema, idempotent reset, and synthetic hospital network generator.
- **Phase 2 — Predictive Intelligence:** Weighted demand forecasting, stockout risk classification, FEFO batch expiry/wastage analysis, and Plotly charts.
- **Phase 3 — Action Engine:** Safety-buffer-protected redistribution proposals and residual MOQ-aware procurement planning.
- **Phase 4 — Crisis Simulation & Explainable Decision Support:** Isolated in-memory demand surge, delivery delay, recall, and combined crisis simulations with an offline deterministic explainer and optional Gemini REST integration.
- **Phase 5 — Demo Polish & Verification:** Dynamically resolved demo scenario presets, non-destructive expired-batch demo preview, semantic status styling, judge-friendly **About / How It Works** documentation tab, and expanded unit/UI smoke tests.

## Running Tests

Run the complete automated test suite:

```bash
python -m pytest -q
```

The latest Phase 4 & Phase 5 verification completed with **45 passing tests** (including mocked Gemini integration tests with no live API calls, dynamic preset tests, Plotly chart tests, and Streamlit `AppTest` smoke tests).

## Demo Scenarios

The application includes five predefined demonstration scenarios:

1. Normal Operations
2. Demand Surge
3. Delivery Disruption
4. Medicine Recall *(dynamically selects an available batch from the loaded dataset, with safe fallback)*
5. Combined Crisis *(uses the same dynamically resolved recall batch)*

These scenarios help demonstrate how the platform responds to changing healthcare supply-chain conditions. To visibly demonstrate an `EXPIRED` batch without altering `data/medisentinel.db`, enable **Simulate Expired-Batch Demo Preview** in the **Predictive Intelligence** tab (or shift the Simulation Date past the earliest batch expiry date).

## Limitations

- The current platform uses simulated healthcare data rather than live hospital integrations.
- Predictions are based on historical simulated consumption and explainable calculation methods.
- Redistribution currently evaluates direct transport routes rather than multi-hop routing.
- In-transit transfer records are not incorporated into the current redistribution calculation.
- Optional Gemini integration is verified with mocked unit tests only; live API calls require a valid `GEMINI_API_KEY`.
- All redistribution and procurement outputs are proposals requiring human review and approval.

## Future Scope

- Integration with real hospital inventory systems.
- Advanced demand forecasting models.
- Multi-hop transport route optimization.
- Real-time supplier and logistics integration.
- Role-based access for healthcare administrators.
- Enhanced supply-chain monitoring and analytics.

## Responsible Use

MediSentinel AI is a prototype decision-support and simulation platform. It is not clinically validated and does not automatically execute medicine transfers or procurement orders. All recommendations require review by authorized personnel.

---

**MediSentinel AI — Predict shortages. Prevent wastage. Strengthen healthcare supply chains.**