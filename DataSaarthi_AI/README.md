# DataSaarthi AI — No-Code Data Storyteller

**DataSaarthi AI** is a local, no-code data storytelling dashboard built with Python 3.11+, Streamlit, pandas, NumPy, Plotly, and ReportLab. Upload any CSV or explore two built-in synthetic demo datasets to automatically profile data quality, generate interactive visuals, ask plain-English questions backed by validated pandas operations, and export a 1-page executive PDF brief. Every core feature works with **zero API keys**. An optional **Groq-powered AI search bar** can be enabled with your own free Groq API key for open-ended, generative Q&A on top of the deterministic engine.

## Key Features

1. **Smart CSV Ingestion & Validation** — Detects UTF-8/UTF-8-BOM/Windows-1252/Latin-1 encodings and comma/semicolon/tab/pipe delimiters, cleans duplicate or blank headers, and gives actionable errors on malformed or empty files.
2. **Honest Data Profiling** — Detects numeric, categorical, date, boolean, and text columns; flags missing values (never silently converted to zero), exact duplicates, constant columns, suspicious negative/placeholder values, and IQR outliers.
3. **Auto-Recommended Interactive Plotly Charts** — Recommends line, bar, histogram, box, and scatter plots based on column types and cardinality, with full interactive controls for chart type, X/Y axes, grouping, and aggregation.
4. **Deterministic Insight Engine** — Calculates totals, averages, medians, top/bottom categories, distribution skewness, monthly period-over-period (MoM) changes, IQR outliers, and valid numeric correlations (with explicit correlation ≠ causation notes).
5. **Natural-Language Question Box** — Parses common analytical questions (e.g., *"Top five products by revenue"*, *"Average sales"*, *"Monthly change in revenue"*, *"Which columns have missing values?"*, *"Compare revenue by region"*) into validated pandas operations, transparently declining unsupported questions instead of inventing results.
6. **Synchronized Global Filters** — Date range, categorical multi-select, numeric range, and missing-value exclusion filters consistently update KPI cards, charts, insights, NL query results, narrative summaries, CSV downloads, and PDF exports.
7. **Evidence-Backed Written Story** — Every numeric claim is calculated directly from the active filtered view, with explicit filter scope, comparison periods, and data caveats.
8. **One-Page Executive PDF Brief (ReportLab)** — Generates a clean, 1-page downloadable PDF with KPIs, dataset profile, findings, quality warnings, and a native ReportLab vector chart (no external browser or Kaleido required).
9. **Two Reproducible Synthetic Demo Datasets** — Includes `data/business_sales_synthetic.csv` and `data/college_club_attendance_synthetic.csv`, clearly labeled as synthetic with intentional missing values, duplicates, constant columns, and anomalies.
10. **Optional Groq AI Search Bar** — An "Ask in Plain English (Groq AI, Beta)" assistant on the **Ask Your Data** page, powered by [Groq](https://groq.com)'s fast LLM API. It reasons over a compact, bounded summary of the *currently filtered* data (schema, KPIs, category leaders, quality warnings, a small row sample) so it can handle paraphrased, compound, and open-ended questions the deterministic engine declines — clearly labeled as generative output, with every network/auth/rate-limit failure handled gracefully instead of crashing the app.

## Optional: Enable the Groq AI Search Bar

1. Get a free API key at [console.groq.com/keys](https://console.groq.com/keys).
2. Either:
   - Paste it into the sidebar under **⚡ Groq AI Search Settings (Optional)** (kept only in your browser session, never written to disk), **or**
   - Set it as an environment variable before launching: `export GROQ_API_KEY=gsk_...` (Windows PowerShell: `$env:GROQ_API_KEY="gsk_..."`).
3. Pick a model (e.g. `llama-3.3-70b-versatile` for quality, `llama-3.1-8b-instant` for speed) and ask a question on the **Ask Your Data** page under "⚡ Ask in Plain English".

Every other feature — profiling, charts, filters, the validated pandas Q&A engine, the narrative, and the PDF export — works fully offline with no key at all.

## Quick Start

### Windows (PowerShell — One Command)
```powershell
.\run_windows.ps1
```

### macOS / Linux (One Command)
```bash
bash run.sh
```

### Manual Cross-Platform Setup
```bash
python -m venv .venv
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
# macOS / Linux:      source .venv/bin/activate

pip install -r requirements.txt
streamlit run app.py
```

## Running Tests

```bash
pytest -v
```
*(All tests also run via Python's built-in `python -m unittest discover -s tests -v`.)*

## Project Structure

```text
DataSaarthi_AI/
├── app.py                         # Streamlit dashboard UI
├── requirements.txt               # Python dependencies
├── run_windows.ps1                # One-command Windows launcher
├── run.sh                         # One-command macOS/Linux launcher
├── README.md                      # Project documentation
├── CLAUDE_HANDOFF.md              # Architecture, test results & next-step roadmap
├── .streamlit/config.toml         # Professional light theme configuration
├── data/
│   ├── business_sales_synthetic.csv
│   └── college_club_attendance_synthetic.csv
├── src/
│   ├── sample_data.py             # Deterministic synthetic datasets & ground truth
│   ├── loader.py                  # CSV encoding/delimiter sniffing & validation
│   ├── profiler.py                # Type inference & data quality diagnostics
│   ├── filters.py                 # Unified sidebar filtering
│   ├── charts.py                  # Chart recommendations & Plotly builders
│   ├── insights.py                # Deterministic KPIs, trends, MoM & correlations
│   ├── nl_query.py                # Rule-based NL parser -> validated pandas ops
│   ├── groq_search.py             # Optional Groq-powered generative AI search bar
│   ├── narrative.py               # Evidence-backed written summary & caveats
│   └── pdf_report.py              # 1-page ReportLab executive PDF generator
└── tests/                         # Unit tests (pytest & unittest compatible)
```
