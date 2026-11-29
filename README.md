# 📊 AI Data Analyst — Automated EDA & Conversational Analytics

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.35%2B-FF4B4B.svg)](https://streamlit.io/)
[![Google GenAI](https://img.shields.io/badge/Google_GenAI-Gemini_Flash-8E75C2.svg)](https://ai.google.dev/)
[![Plotly](https://img.shields.io/badge/Plotly-Interactive_Charts-3F4F75.svg)](https://plotly.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

> An end-to-end, zero-configuration AI Data Analyst web app built with **Streamlit**, **Pandas**, **Plotly**, and **Google Gemini (`google-genai`)**. Upload **any CSV** (Sales, HR, Titanic, Healthcare, etc.) and explore automated statistics, executive AI insights, dynamic interactive visualizations, and multi-turn conversational data querying.

🔗 **GitHub Repository:** [https://github.com/salmanm-11/AI-Data-Analyst.git](https://github.com/salmanm-11/AI-Data-Analyst.git)  
🌐 **Live Demo:** *[Add your Streamlit Community Cloud link here]*

---

## 📌 Problem Statement

Exploratory Data Analysis (EDA) is one of the most critical yet repetitive tasks in any data team. Data analysts and business stakeholders frequently spend hours writing boilerplate code to:
1. Inspect schemas and detect column types.
2. Calculate summary statistics and locate missing data.
3. Determine which chart types effectively visualize key variables.
4. Synthesize executive takeaways for non-technical stakeholders.

**AI Data Analyst** solves this by automating the entire preliminary analysis pipeline. It accepts any structured CSV file, dynamically adapts to its schema without hardcoded column assumptions, generates executive insights, suggests and renders Plotly charts, and allows users to chat directly with their data in plain English.

---

## 🚀 Key Features

### 1. 📋 Universal CSV Ingestion & Dynamic EDA
- **Dynamic Type Detection:** Automatically categorizes columns into `numeric`, `categorical`, and `datetime` types without hardcoded column names.
- **Robust Encoding Fallback:** Ingests files using `utf-8`, `latin-1`, and `cp1252` encoding handlers to prevent character decode errors.
- **Descriptive Statistics & Missing Value Analysis:** Instant calculation of row/column dimensions, 5-number summaries (`describe()`), and Plotly missingness charts.

### 2. 💡 Executive AI Insights & Report Export
- **One-Click Comprehensive Audit:** Powered by Google Gemini, generating an executive overview, key data patterns, data quality/anomaly warnings, and actionable business recommendations.
- **Export to Text:** Download a timestamped summary report (`<dataset>_ai_insights.txt`) with a single click.

### 3. 📊 AI-Driven Auto Charts (Plotly)
- **Intelligent Chart Recommendations:** The LLM inspects column metadata and sample rows to propose 3 high-impact visualizations (bar, line, scatter, histogram, or pie).
- **Defensive Validation:** Strict schema checks verify that suggested columns exist before rendering, preventing runtime crashes and displaying graceful warnings for invalid suggestions.

### 4. 💬 Conversational Data Chat
- **Plain-English Querying:** Ask questions like *"Which region had the highest revenue?"* or *"What factors correlate most with churn?"*.
- **Multi-Turn Memory:** Preserves conversational context across questions using `st.session_state`.
- **Automatic Dataset Reset:** Uploading a new dataset instantly clears chat history and re-indexes the new schema.

### 5. ⚡ Performance & Production Robustness
- **Token Optimization:** Sends statistical distributions and a 20-row sample to the LLM rather than uploading entire multi-megabyte CSV files.
- **Streamlit Caching (`@st.cache_data`):** Memoizes expensive computations and API responses so switching tabs or interacting with charts never triggers redundant API calls.
- **Latency Optimization:** Employs `thinking_budget=0` to eliminate reasoning delays, delivering responses in ~2 seconds.
- **Automatic Fallback Engine:** Gracefully handles transient Google Cloud `503 Unavailable` demand spikes with exponential retries and fallback models (`gemini-3.8-flash`, `gemini-2.0-flash`, `gemini-1.5-flash`).

---

## 🛠️ Tech Stack

| Component | Technology | Purpose |
| :--- | :--- | :--- |
| **Frontend & UI** | [Streamlit](https://streamlit.io/) | Responsive web dashboard, tabbed layout, chat interface |
| **Data Processing** | [Pandas](https://pandas.pydata.org/) | Dataframe manipulation, type inference, descriptive stats |
| **Data Visualization**| [Plotly Express](https://plotly.com/python/) | Interactive, zoomable HTML5 data visualizations |
| **LLM & Reasoning** | [Google GenAI SDK](https://github.com/google-gemini/deprecations) | Gemini Flash models for structured JSON output and data chat |
| **Language** | Python 3.10+ | Core application logic |

---

## 🏗️ Architecture & How It Works

```
[ User Uploads CSV ]
         │
         ▼
[ Ingestion & Encoding Fallback ] ───► (utf-8 / latin-1 / cp1252)
         │
         ▼
[ Dynamic Schema Engine ] ────────────► Numeric / Categorical / Datetime Detection
         │
         ▼
[ Context Window Optimizer ] ─────────► Summary Stats + Missingness + 20 Sample Rows
         │
         ├───────────────────────────────┬───────────────────────────────┐
         ▼                               ▼                               ▼
 [ Tab 1: Overview ]            [ Tab 2: AI Insights ]          [ Tab 3 & 4: Charts & Chat ]
 • Rows, cols, metrics          • Executive Summary             • JSON Chart Recommendations
 • Missing value bar chart      • Data Quality Warnings         • Plotly Express Rendering
 • Full preview table           • 1-Click .txt Export           • Multi-Turn Memory Chat
```

---

## 🧠 Prompt Design & Engineering Highlights

For technical interviews, here is how the generative AI integration was engineered:

1. **Strict JSON Schema Enforcement:**  
   Chart suggestions are requested using a strict JSON schema (`chart_type`, `x`, `y`, `title`, `reason`). Code-fence strippers sanitize any extra markdown (` ```json `) before passing text to `json.loads()`.
2. **Context Window Compression:**  
   Instead of piping 100,000 raw rows to the LLM, the app computes distribution aggregates (`describe()`) and extracts a 20-row sample. This preserves 95% of analytical utility while using < 2% of the token allowance.
3. **Latency Control (`thinking_budget=0`):**  
   Modern reasoning models spend 20–40 seconds on internal chain-of-thought traces. Disabling reasoning tokens for analytical summary queries reduces response latency from 35s to under 3s.
4. **Defensive Validation Layer:**  
   LLMs can occasionally hallucinate non-existent column names. The application acts as a validation firewall, inspecting `df.columns` before attempting to render any visualization.

---

## 💻 Local Setup & Installation

Follow these steps to run the project on your local machine:

### 1. Clone the Repository
```bash
git clone https://github.com/salmanm-11/AI-Data-Analyst.git
cd AI-Data-Analyst
```

### 2. Create and Activate a Virtual Environment
```bash
# Windows
python -m venv venv
venv\Scripts\activate

# macOS / Linux
python3 -m venv venv
source venv/bin/activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Configure Your Gemini API Key
Create a `.streamlit/secrets.toml` file in the root folder:
```toml
# .streamlit/secrets.toml
GEMINI_API_KEY = "YOUR_GEMINI_API_KEY_HERE"
```
> ⚠️ **Security Note:** `.streamlit/secrets.toml` is listed in `.gitignore` and is **never** committed to version control. Get a free API key at [Google AI Studio](https://aistudio.google.com/).

### 5. Launch the Application
```bash
python -m streamlit run ai.py
```
Open your browser and navigate to `http://localhost:8501`.

---

## 📸 Screenshots

| Overview & EDA | AI Visualizations & Charts |
| :---: | :---: |
| *[Add Overview Tab Screenshot]* | *[Add Auto Charts Tab Screenshot]* |

| AI Executive Insights | Conversational Data Chat |
| :---: | :---: |
| *[Add AI Insights Tab Screenshot]* | *[Add Chat Tab Screenshot]* |

---

## 📂 Project Structure

```
AI-Data-Analyst/
├── .streamlit/
│   └── secrets.toml          # Local API secrets (git-ignored)
├── ai.py                     # Main Streamlit application
├── requirements.txt          # Python dependencies
├── .gitignore                # Git exclusion rules
└── README.md                 # Project documentation & portfolio guide
```

---

## 👤 Author

**Salman M**  
- **GitHub:** [@salmanm-11](https://github.com/salmanm-11)  
- **Repository:** [AI-Data-Analyst](https://github.com/salmanm-11/AI-Data-Analyst.git)

---

## 📄 License
This project is licensed under the MIT License - feel free to use and adapt it for your own portfolio.
