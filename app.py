"""Streamlit frontend for the Personal AI Data Analyst project."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from analyst import (
    ask_llm,
    extract_python_code,
    get_ollama_status,
    load_data,
    list_ollama_models,
    prompt_to_code,
    run_code,
    suggest_chart_prompts,
    suggest_cleaning_actions,
    suggest_prompts,
    validate_python_code,
)


def build_llm_prompt(df: pd.DataFrame, user_prompt: str) -> str:
    """Create a compact schema-aware prompt for Ollama."""
    schema = "\n".join(f"- {column}: {dtype}" for column, dtype in df.dtypes.items())
    preview = df.head(5).to_csv(index=False)
    return (
        "You are a helpful data analyst and must respond with Python code only.\n"
        "Return code inside a ```python ... ``` block.\n"
        "The pandas DataFrame is already loaded as `df`.\n"
        "Use pandas for data manipulation and matplotlib for charts.\n"
        "Do not call plt.show().\n"
        "Return syntactically valid Python only.\n"
        "Do not split string literals, identifiers, or arguments across lines.\n"
        "If you want to return text, assign it to `result`.\n"
        "If you want to return a table, assign a pandas DataFrame to `result`.\n"
        "If you generate a chart, create it with matplotlib and do not save it manually.\n\n"
        "Dataset schema:\n"
        f"{schema}\n\n"
        "Dataset preview (CSV):\n"
        f"{preview}\n"
        f"User request: {user_prompt}\n"
    )


st.set_page_config(page_title="Personal AI Data Analyst", layout="wide")
st.title("Personal AI Data Analyst")
st.caption("Upload a flat file, pick a suggested analysis, or ask a custom data question.")

st.sidebar.header("Settings")
use_llm = st.sidebar.checkbox("Use local LLM (Ollama) for custom prompts", value=False)
llm_model = st.sidebar.text_input("Ollama model name", value="llama3.2:1b")
ollama_status = get_ollama_status()
ollama_models = list_ollama_models()

if ollama_status["ready"]:
    st.sidebar.success(f"Ollama ready: {ollama_status['path']}")
elif ollama_status["installed"]:
    st.sidebar.warning(str(ollama_status["message"]))
else:
    st.sidebar.info(str(ollama_status["message"]))

if ollama_models:
    st.sidebar.caption("Installed models: " + ", ".join(ollama_models[:5]))
else:
    st.sidebar.caption("Installed models: none")

st.sidebar.markdown(
    "If `ollama` is not installed locally, leave the LLM option off and use the built-in prompts."
)

uploaded = st.file_uploader("Upload CSV, Excel, or JSON", type=["csv", "xls", "xlsx", "json"])
if uploaded is None:
    st.info("Upload a CSV, XLSX, or JSON file to get started.")
    st.stop()

try:
    df = load_data(uploaded)
except Exception as exc:
    st.error(f"Failed to load file: {exc}")
    st.stop()

st.success(f"File loaded successfully: {len(df):,} rows x {len(df.columns):,} columns")

with st.expander("Preview data (first 100 rows)", expanded=True):
    st.dataframe(df.head(100), use_container_width=True)

cleaning_suggestions = suggest_cleaning_actions(df)
with st.expander("Data Cleaning Suggestions", expanded=True):
    st.caption("These suggestions are generated deterministically from missing values, duplicates, and likely type issues.")
    for item in cleaning_suggestions:
        st.write(f"- {item}")

chart_suggestions = suggest_chart_prompts(df)
suggestions = suggest_prompts(df)

if chart_suggestions:
    st.markdown("## Suggested Charts")
    selected_chart = st.selectbox("Choose a chart prompt", options=chart_suggestions)
else:
    selected_chart = None

st.markdown("## Suggested Analyses")
left_col, right_col = st.columns([3, 1])

with left_col:
    selected_prompt = st.selectbox("Choose a suggested analysis prompt", options=suggestions)
    prompt_mode_options = ["Analysis suggestions"]
    if chart_suggestions:
        prompt_mode_options.insert(0, "Chart suggestions")
    prompt_mode = st.radio("Prompt source", options=prompt_mode_options, horizontal=True)
    custom_prompt = st.text_area(
        "Or write your own question",
        height=100,
        placeholder="Example: Create a line chart of price over date.",
    )

with right_col:
    st.markdown("**Quick actions**")
    if st.button("Show suggestions again"):
        if chart_suggestions:
            st.write("Chart suggestions:")
            for item in chart_suggestions:
                st.write(f"- {item}")
            st.write("Analysis suggestions:")
        for item in suggestions:
            st.write(f"- {item}")

if custom_prompt.strip():
    final_prompt = custom_prompt.strip()
elif prompt_mode == "Chart suggestions" and selected_chart:
    final_prompt = selected_chart
else:
    final_prompt = selected_prompt

st.markdown("### Final prompt")
st.write(final_prompt)

if st.button("Run analysis", type="primary"):
    generated_code = None
    with st.spinner("Running analysis..."):
        generated_code = prompt_to_code(final_prompt, df)

        if generated_code is not None:
            result = run_code(df, generated_code)
        elif use_llm:
            llm_output = ask_llm(build_llm_prompt(df, final_prompt), model=llm_model)
            if llm_output.startswith("[LLM-model-missing]"):
                st.warning(
                    f"The model `{llm_model}` is not installed yet. Pull it first with `ollama pull {llm_model}`."
                )
                st.code(llm_output)
                st.stop()
            if llm_output.startswith("[LLM-memory]"):
                st.warning(
                    "The selected Ollama model is installed, but this machine does not currently have enough available memory to run it."
                )
                st.markdown(
                    "Try a smaller model such as `llama3.2:1b` or `llama3.2`, then enter that model name in the sidebar."
                )
                st.code(llm_output)
                st.stop()
            if llm_output.startswith("[LLM-"):
                st.warning(
                    "The local LLM is unavailable or returned an error, so this custom prompt could not be run."
                )
                st.code(llm_output)
                st.stop()

            generated_code = extract_python_code(llm_output)
            if not generated_code:
                st.error("The LLM did not return a Python code block.")
                st.write(llm_output)
                st.stop()
            syntax_error = validate_python_code(generated_code)
            if syntax_error:
                st.error("The local model returned malformed Python, so the app did not run it.")
                st.caption(
                    "Try a more specific prompt such as 'Calculate the 10-day moving average of price using date and show a line chart.'"
                )
                st.code(syntax_error)
                st.stop()

            result = run_code(df, generated_code)
        else:
            st.error(
                "This custom prompt does not match a built-in analysis pattern. Enable the local LLM in the sidebar or use one of the suggested prompts."
            )
            st.stop()

    if generated_code:
        with st.expander("Generated Python code"):
            st.code(generated_code, language="python")

    if result["type"] == "text":
        st.markdown("#### Output")
        st.text(result["output"])
    elif result["type"] == "dataframe":
        st.markdown("#### Output Table")
        st.dataframe(result["df"], use_container_width=True)
        csv_bytes = result["df"].to_csv(index=False).encode("utf-8")
        st.download_button(
            "Download result as CSV",
            data=csv_bytes,
            file_name="result.csv",
            mime="text/csv",
        )
    elif result["type"] == "image":
        st.markdown("#### Output Chart")
        st.image(result["path"], use_container_width=True)
    else:
        st.write("Unknown result type", result)
