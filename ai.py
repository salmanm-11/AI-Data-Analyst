import json
import re
import time
import pandas as pd
import plotly.express as px
import streamlit as st
from google import genai

# ==============================================================================
# Configuration & Page Setup
# ==============================================================================
MODEL = "gemini-3.8-flash"

st.set_page_config(
    page_title="AI Data Analyst",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ==============================================================================
# Helper Functions: Data Processing & Summarization
# ==============================================================================
def get_gemini_client(api_key=None):
    """
    Initializes and returns the Google GenAI client using the provided API key
    or the key stored in Streamlit secrets (.streamlit/secrets.toml).
    """
    if not api_key:
        api_key = st.secrets.get("GEMINI_API_KEY", None)
    if not api_key:
        return None
    try:
        return genai.Client(api_key=api_key)
    except Exception as e:
        st.error(f"Error initializing Gemini client: {e}")
        return None


@st.cache_data(show_spinner=False)
def load_csv(file_bytes, filename: str):
    """
    Reads a CSV from in-memory bytes, attempting standard encodings
    (utf-8, latin-1, cp1252) to gracefully handle international or legacy CSVs.
    Cached so re-renders do not reload from scratch.
    """
    for enc in ("utf-8", "latin-1", "cp1252"):
        try:
            import io
            return pd.read_csv(io.BytesIO(file_bytes), encoding=enc)
        except UnicodeDecodeError:
            continue
        except pd.errors.EmptyDataError:
            raise ValueError("The uploaded CSV file is empty.")
        except Exception as e:
            raise ValueError(f"Could not parse CSV: {e}")

    raise ValueError("Could not decode this file. Please verify it is a valid CSV.")


def build_summary(df: pd.DataFrame) -> dict:
    """
    Dynamically identifies column types (numeric, categorical, datetime)
    without hardcoding any names, and counts missing values.
    """
    # 1. Numeric columns
    numeric = df.select_dtypes(include="number").columns.tolist()

    # 2. Datetime columns
    date_cols = df.select_dtypes(include=["datetime", "datetimetz"]).columns.tolist()
    remaining_objs = [
        col for col in df.select_dtypes(include=["object"]).columns if col not in date_cols
    ]
    for col in remaining_objs:
        sample = df[col].dropna().head(10)
        if not sample.empty:
            try:
                pd.to_datetime(sample, errors="raise")
                date_cols.append(col)
            except (ValueError, TypeError):
                pass

    # 3. Categorical columns
    categorical = [
        col
        for col in df.select_dtypes(include=["object", "category", "string"]).columns
        if col not in date_cols
    ]

    missing = df.isna().sum()

    return {
        "rows": len(df),
        "columns": len(df.columns),
        "numeric": numeric,
        "categorical": categorical,
        "datetime": date_cols,
        "missing": missing[missing > 0].sort_values(ascending=False),
    }


def build_data_context(df: pd.DataFrame, info: dict) -> str:
    """
    Extracts a lightweight representation (schema, statistics, missing values,
    and first 20 rows) so Gemini can analyze the data without sending the full dataset.
    """
    parts = [
        f"Dataset Shape: {info['rows']:,} rows, {info['columns']} columns.",
        f"Columns & Types:\n{dict(df.dtypes.astype(str))}",
    ]

    if info["numeric"]:
        parts.append(
            f"Numeric Summary (describe):\n{df[info['numeric']].describe().round(2).to_string()}"
        )
    else:
        parts.append("Numeric Summary: No numeric columns found in this dataset.")

    if len(info["missing"]) > 0:
        parts.append(f"Missing Values per Column:\n{info['missing'].to_string()}")
    else:
        parts.append("Missing Values: None (0 missing cells).")

    # Send first 20 rows formatted as CSV
    sample_csv = df.head(20).to_csv(index=False)
    parts.append(f"First 20 Sample Rows:\n{sample_csv}")

    return "\n\n".join(parts)


def clean_json_response(raw_text: str) -> str:
    """
    Strips markdown code fences (```json ... ```) from LLM output for safe JSON parsing.
    """
    cleaned = raw_text.strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    return cleaned.strip()


# ==============================================================================
# Resilient Multi-Model Gemini Caller
# ==============================================================================
def generate_content_resilient(client, contents, preferred_model=MODEL) -> str:
    """
    Attempts generation with the preferred model. If Google's servers return
    a 503 (high demand overload) or 404, it immediately switches to alternative
    active models (gemini-2.0-flash, gemini-2.5-flash, gemini-3.8-flash) so
    the user is never blocked by temporary Google server traffic spikes.
    """
    candidates = [preferred_model, "gemini-2.0-flash", "gemini-2.5-flash", "gemini-3.8-flash"]
    candidates = list(dict.fromkeys(candidates))

    last_error = None
    for model_name in candidates:
        try:
            response = client.models.generate_content(
                model=model_name,
                contents=contents,
            )
            return response.text
        except Exception as e:
            last_error = e
            err_text = str(e)
            # If temporary 503 spike or 404, smoothly hop to the next model
            if "503" in err_text or "UNAVAILABLE" in err_text or "404" in err_text or "NOT_FOUND" in err_text:
                continue
            raise e

    raise last_error


@st.cache_data(show_spinner=False)
def generate_insights_cached(data_context: str, model_name: str, _api_key: str) -> str:
    """
    Generates a structured executive data analysis report using Gemini.
    Cached by data_context so identical datasets do not re-trigger API calls.
    """
    client = genai.Client(api_key=_api_key)
    prompt = f"""
You are a Senior Principal Data Analyst.
Review the following dataset summary, statistics, and 20 sample rows:

{data_context}

Provide a concise, high-impact analytical summary:
1. 📌 **Executive Overview**: What this dataset represents and overall health (2-3 sentences).
2. 🔍 **Key Patterns & Trends**: Top 3 notable patterns or correlations observed.
3. ⚠️ **Data Quality & Anomaly Flags**: Missing values or distribution anomalies.
4. 💡 **Actionable Business Recommendations**: Top 3 concrete next steps.

Be direct, punchy, and format with clear bullet points. Avoid preamble or filler text.
"""
    return generate_content_resilient(client, prompt, preferred_model=model_name)


@st.cache_data(show_spinner=False)
def get_chart_suggestions_cached(columns_summary: str, sample_csv: str, model_name: str, _api_key: str) -> str:
    """
    Asks Gemini for 3 chart recommendations as strict JSON.
    Cached so re-visiting the Charts tab is instantaneous.
    """
    client = genai.Client(api_key=_api_key)
    prompt = f"""
You are an expert data analyst and visualization specialist.
Columns:
{columns_summary}

First sample rows:
{sample_csv}

Suggest exactly 3 diverse, insightful, and meaningful charts.
Return ONLY a valid JSON array of objects. Do NOT include markdown code blocks, preambles, or additional notes.

Schema:
[
  {{
    "chart_type": "bar" | "line" | "scatter" | "histogram" | "pie",
    "x": "<exact column name for X axis or categories>",
    "y": "<exact column name for Y axis or values; can be null if histogram of single column>",
    "title": "<short descriptive chart title>",
    "reason": "<one-line explanation of what business or data question this chart answers>"
  }}
]

Rules:
1. Column names must strictly exist in the provided columns.
2. If numeric columns are missing, only suggest count-based bar, histogram, or pie charts on categorical columns.
3. Keep reasons concise and actionable.
"""
    return generate_content_resilient(client, prompt, preferred_model=model_name)


def answer_data_question(client, model_name: str, question: str, data_context: str, chat_history: list):
    """
    Sends conversational user queries with dataset context and multi-turn history.
    """
    history_text = ""
    for msg in chat_history[-6:]:
        speaker = "User" if msg["role"] == "user" else "Data Analyst"
        history_text += f"{speaker}: {msg['content']}\n"

    system_prompt = f"""
You are an expert AI Data Analyst. You are helping a user analyze their uploaded dataset.
Here is the context and summary statistics of the dataset:

{data_context}

Your instructions:
1. Answer the user's question accurately based on the dataset summary, statistics, and sample rows provided.
2. Be concise, direct, and professional.
3. If an answer cannot be deduced with certainty from the 20-row sample and summary, explain what the summary does show and state what exact groupby/filter would compute it.
4. Format key numbers and metrics with markdown.
"""

    user_prompt = f"""Conversation History:
{history_text}
User Question: {question}
"""

    return generate_content_resilient(client, [system_prompt, user_prompt], preferred_model=model_name)


def render_suggested_charts(df: pd.DataFrame, suggestions: list):
    """
    Validates LLM chart suggestions against DataFrame columns
    and renders them safely using Plotly Express.
    """
    valid_types = ["bar", "line", "scatter", "histogram", "pie"]

    for i, item in enumerate(suggestions, 1):
        if not isinstance(item, dict):
            st.warning(f"Suggestion #{i} is formatted incorrectly. Skipping.")
            continue

        chart_type = str(item.get("chart_type", "")).lower()
        x_col = item.get("x")
        y_col = item.get("y")
        title = item.get("title", f"Chart #{i}")
        reason = item.get("reason", "")

        # 1. Validate chart type
        if chart_type not in valid_types:
            st.warning(f"Skipped '{title}': unsupported chart type '{chart_type}'.")
            continue

        # 2. Validate column existence
        if x_col and x_col not in df.columns:
            st.warning(f"Skipped '{title}': column '{x_col}' does not exist in the dataset.")
            continue

        if y_col and y_col not in df.columns:
            st.warning(f"Skipped '{title}': column '{y_col}' does not exist in the dataset.")
            continue

        # 3. Draw chart safely
        try:
            st.markdown(f"#### {i}. {title}")
            if reason:
                st.caption(f"💡 **Insight:** {reason}")

            if chart_type == "bar":
                fig = px.bar(df, x=x_col, y=y_col, title=title, template="plotly_white")
            elif chart_type == "line":
                fig = px.line(df, x=x_col, y=y_col, title=title, template="plotly_white")
            elif chart_type == "scatter":
                fig = px.scatter(df, x=x_col, y=y_col, title=title, template="plotly_white")
            elif chart_type == "histogram":
                fig = px.histogram(df, x=x_col, y=y_col, title=title, template="plotly_white")
            elif chart_type == "pie":
                fig = px.pie(df, names=x_col, values=y_col, title=title, template="plotly_white")

            st.plotly_chart(fig, use_container_width=True)
            st.divider()

        except Exception as err:
            st.warning(f"Could not render chart '{title}': {err}")


# ==============================================================================
# UI Sidebar & File Upload
# ==============================================================================
with st.sidebar:
    st.header("⚙️ Controls")
    uploaded = st.file_uploader("Upload any CSV file", type=["csv"])
    
    api_key_override = st.text_input(
        "🔑 Gemini API Key",
        value=st.secrets.get("GEMINI_API_KEY", ""),
        type="password",
        help="Paste a new API key here to immediately bypass daily quota limits.",
    )
    
    model_choice = st.selectbox(
        "🤖 AI Model",
        options=["gemini-2.0-flash", "gemini-2.5-flash", "gemini-3.8-flash"],
        index=0,
        help="Select the AI model. If Google reports high demand on one, switch here.",
    )
    
    st.markdown("---")
    st.markdown("### 💡 About")
    st.caption(
        "Upload any CSV file (Sales, HR, Titanic, etc.). "
        "The app dynamically detects data types, generates AI insights, "
        "creates custom Plotly charts, and lets you chat with your data."
    )

if uploaded is None:
    st.title("📊 AI Data Analyst")
    st.info("👈 Please upload a CSV file from the sidebar to begin.")
    st.session_state.clear()
    st.stop()

# Reset state when a new file is uploaded
if "last_uploaded_file" not in st.session_state or st.session_state["last_uploaded_file"] != uploaded.name:
    st.session_state["last_uploaded_file"] = uploaded.name
    st.session_state.pop("ai_insights_text", None)
    st.session_state.pop("chart_suggestions", None)
    st.session_state["chat_messages"] = []

# Initialize chat storage
if "chat_messages" not in st.session_state:
    st.session_state["chat_messages"] = []

# Load data safely
try:
    file_bytes = uploaded.getvalue()
    df = load_csv(file_bytes, uploaded.name)
except Exception as e:
    st.error(f"❌ File loading error: {e}")
    st.stop()

if df.empty:
    st.warning("⚠️ The uploaded CSV file has no rows or columns.")
    st.stop()

# Build dataset summary
info = build_summary(df)
data_context = build_data_context(df, info)
api_key = api_key_override.strip() if api_key_override else st.secrets.get("GEMINI_API_KEY", "")

# Header & Top Metrics
st.title(f"📊 Dataset: {uploaded.name}")

c1, c2, c3, c4 = st.columns(4)
c1.metric("Rows", f"{info['rows']:,}")
c2.metric("Columns", info["columns"])
c3.metric("Numeric Columns", len(info["numeric"]))
c4.metric("Missing Cells", int(df.isna().sum().sum()))

# ==============================================================================
# Main Content Tabs (Overview, AI Insights, Charts, Chat)
# ==============================================================================
tab_overview, tab_insights, tab_charts, tab_chat = st.tabs([
    "📋 Overview",
    "💡 AI Insights",
    "📊 Charts",
    "💬 Chat"
])

# ------------------------------------------------------------------------------
# Tab 1: Overview
# ------------------------------------------------------------------------------
with tab_overview:
    st.subheader("Data Preview (First 20 Rows)")
    st.dataframe(df.head(20), use_container_width=True)

    st.subheader("Summary Statistics")
    if info["numeric"]:
        st.dataframe(df[info["numeric"]].describe().T, use_container_width=True)
    else:
        st.info("No numeric columns found in this dataset.")

    st.subheader("Column Information")
    col_summary_df = pd.DataFrame({
        "Column": df.columns,
        "Data Type": df.dtypes.astype(str),
        "Non-Null Count": df.notna().sum(),
        "Missing Count": df.isna().sum(),
        "Missing %": (df.isna().mean() * 100).round(2).astype(str) + "%"
    })
    st.dataframe(col_summary_df, use_container_width=True)

    if len(info["missing"]) > 0:
        st.subheader("Missing Values Chart")
        fig_missing = px.bar(
            info["missing"],
            labels={"index": "Column", "value": "Missing count"},
            template="plotly_white",
            title="Missing Count by Column",
        )
        st.plotly_chart(fig_missing, use_container_width=True)

# ------------------------------------------------------------------------------
# Tab 2: AI Insights
# ------------------------------------------------------------------------------
with tab_insights:
    st.subheader("💡 Automated AI Insights")
    st.write("Generate an executive analytical summary of data patterns, anomalies, and recommendations.")

    if not api_key:
        st.warning("⚠️ Please configure `GEMINI_API_KEY` in `.streamlit/secrets.toml` to generate AI insights.")
    else:
        btn_col, dl_col = st.columns([2, 5])
        
        generate_clicked = btn_col.button("✨ Generate AI Insights", type="primary")
        
        if generate_clicked or "ai_insights_text" in st.session_state:
            if generate_clicked:
                st.session_state.pop("ai_insights_text", None)
                generate_insights_cached.clear()
                with st.spinner("Analyzing dataset patterns and synthesizing insights with Gemini..."):
                    try:
                        insights = generate_insights_cached(data_context, model_choice, api_key)
                        st.session_state["ai_insights_text"] = insights
                    except Exception as err:
                        err_str = str(err)
                        if "429" in err_str or "RESOURCE_EXHAUSTED" in err_str:
                            st.warning(
                                "🛑 **Daily Free Quota Limit Reached (20 requests/day).**\n\n"
                                "This API key has reached Google's 20-request daily limit.\n\n"
                                "👉 **To continue right now:** Open [Google AI Studio](https://aistudio.google.com/), click **Create API Key in a new project**, and paste the new key in the **🔑 Gemini API Key** box in the sidebar!"
                            )
                        elif "503" in err_str or "UNAVAILABLE" in err_str:
                            st.warning("⏳ Google's Gemini servers are currently experiencing high demand. Please wait a few moments and click again.")
                        else:
                            st.error(f"Failed to generate insights: {err}")

            if "ai_insights_text" in st.session_state:
                current_insights = st.session_state["ai_insights_text"]
                st.markdown(current_insights)
                
                # Download insights report button
                report_text = f"""==================================================
AI DATA ANALYST REPORT: {uploaded.name}
==================================================
Rows: {info['rows']} | Columns: {info['columns']}
Numeric Columns: {', '.join(info['numeric']) if info['numeric'] else 'None'}
Missing Cells: {int(df.isna().sum().sum())}

--------------------------------------------------
AI EXECUTIVE SUMMARY & RECOMMENDATIONS
--------------------------------------------------
{current_insights}
"""
                st.download_button(
                    label="📥 Download Insights as Text",
                    data=report_text,
                    file_name=f"{uploaded.name}_ai_insights.txt",
                    mime="text/plain",
                )

# ------------------------------------------------------------------------------
# Tab 3: Charts
# ------------------------------------------------------------------------------
with tab_charts:
    st.subheader("📊 AI Auto-Suggested Charts")
    st.write("Gemini inspects column distributions and sample rows to recommend the top 3 visual charts.")

    if not api_key:
        st.warning("⚠️ Please configure `GEMINI_API_KEY` in `.streamlit/secrets.toml` to generate charts.")
    else:
        if st.button("🎨 Suggest & Render Charts", type="primary"):
            st.session_state.pop("chart_suggestions", None)
            get_chart_suggestions_cached.clear()
            with st.spinner("Generating chart suggestions with Gemini..."):
                try:
                    columns_str = str(dict(df.dtypes.astype(str)))
                    sample_str = df.head(5).to_csv(index=False)
                    raw_suggestions = get_chart_suggestions_cached(columns_str, sample_str, model_choice, api_key)
                    cleaned_json = clean_json_response(raw_suggestions)
                    parsed = json.loads(cleaned_json)

                    if isinstance(parsed, list):
                        st.session_state["chart_suggestions"] = parsed
                    else:
                        st.error("Gemini did not return a valid list of charts. Please retry.")
                except json.JSONDecodeError as jde:
                    st.error(f"Failed to parse chart suggestions JSON: {jde}")
                except Exception as err:
                    err_str = str(err)
                    if "429" in err_str or "RESOURCE_EXHAUSTED" in err_str:
                        st.warning(
                            "🛑 **Daily Free Quota Limit Reached (20 requests/day).**\n\n"
                            "Paste a new key from [Google AI Studio](https://aistudio.google.com/) into the sidebar to continue."
                        )
                    elif "503" in err_str or "UNAVAILABLE" in err_str:
                        st.warning("⏳ Google's Gemini servers are currently experiencing high demand. Please wait a few moments and click again.")
                    else:
                        st.error(f"API Error generating charts: {err}")

        if "chart_suggestions" in st.session_state:
            st.divider()
            render_suggested_charts(df, st.session_state["chart_suggestions"])

# ------------------------------------------------------------------------------
# Tab 4: Chat
# ------------------------------------------------------------------------------
with tab_chat:
    st.subheader("💬 Chat With Your Data")
    st.caption("Ask questions about this dataset in plain English. Multi-turn conversation is preserved.")

    client = get_gemini_client(api_key)
    if not client:
        st.info("⚠️ Add your Gemini API key to `.streamlit/secrets.toml` to enable data chat.")
    else:
        # Render previous chat history
        for msg in st.session_state["chat_messages"]:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])

        # Chat input box
        if question := st.chat_input("Ask a question about this dataset..."):
            st.chat_message("user").markdown(question)
            st.session_state["chat_messages"].append({"role": "user", "content": question})

            with st.chat_message("assistant"):
                with st.spinner("Analyzing dataset..."):
                    try:
                        answer = answer_data_question(
                            client=client,
                            model_name=model_choice,
                            question=question,
                            data_context=data_context,
                            chat_history=st.session_state["chat_messages"],
                        )
                        st.markdown(answer)
                        st.session_state["chat_messages"].append({"role": "assistant", "content": answer})
                    except Exception as err:
                        err_str = str(err)
                        if "429" in err_str or "RESOURCE_EXHAUSTED" in err_str:
                            st.warning(
                                "🛑 **Daily Free Quota Limit Reached (20 requests/day).**\n\n"
                                "Paste a new key from [Google AI Studio](https://aistudio.google.com/) into the sidebar to continue."
                            )
                        elif "503" in err_str or "UNAVAILABLE" in err_str:
                            st.warning("⏳ Google's Gemini servers are currently experiencing high demand. Please wait a few moments and ask again.")
                        else:
                            st.error(f"Error answering question: {err}")
