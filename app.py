"""Streamlit frontend for the Personal AI Data Analyst project."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

import theme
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

# True in the live demo, where Python runs inside the visitor's browser and Ollama is not available.
IN_BROWSER = sys.platform == "emscripten"
SAMPLE_FILE = Path(__file__).parent / "sample_sales.csv"
REPO_URL = "https://github.com/Syed-Abdullah-Hassan-Zaidi0/Personal-AI-Data-Analyst"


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
theme.apply()
TITLE = "Personal AI Data Analyst"
INTRO = "Upload a flat file, pick a suggested analysis, or ask a custom data question."
hero = st.empty()
theme.horizon(hero, TITLE, INTRO, st.session_state.get("skyline"))


def update_skyline(skyline: dict | None) -> None:
    """Redraw the header only when the data behind it changes."""
    if skyline != st.session_state.get("skyline"):
        st.session_state["skyline"] = skyline
        theme.horizon(hero, TITLE, INTRO, skyline)


if IN_BROWSER:
    use_llm, llm_model = False, ""
    st.sidebar.header("Live demo")
    st.sidebar.write("Python runs inside your browser. Your file stays on your device and is not uploaded.")
    st.sidebar.write(
        "Suggested prompts work here. For free-form questions with a local AI model, "
        f"[run the app on your computer]({REPO_URL})."
    )
else:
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

with theme.window("load", "Load a file"):
    uploaded = st.file_uploader("Upload CSV, Excel, or JSON", type=["csv", "xls", "xlsx", "json"])
    if uploaded is not None:
        st.session_state["use_sample"] = False
    elif not st.session_state.get("use_sample"):
        update_skyline(None)
        st.info("Upload a CSV, XLSX, or JSON file to get started. No file at hand? Try the sample data.")
        st.button("Use sample data", on_click=st.session_state.update, args=({"use_sample": True},))
        st.stop()

    source = uploaded if uploaded is not None else SAMPLE_FILE
    try:
        df = load_data(source)
    except Exception as exc:
        st.error(f"Failed to load file: {exc}")
        st.stop()

    update_skyline(theme.skyline_from(df, source.name))
    st.success(f"File loaded successfully: {len(df):,} rows x {len(df.columns):,} columns")
    if uploaded is None:
        st.caption("This is simulated sales data. Upload your own file to replace it.")

preview_col, cleaning_col = st.columns([3, 2], gap="medium")

with preview_col:
    with st.expander("Preview data (first 100 rows)", expanded=True):
        st.dataframe(df.head(100), width="stretch")

cleaning_suggestions = suggest_cleaning_actions(df)
with cleaning_col:
    with st.expander("Data cleaning suggestions", expanded=True):
        st.caption(
            "These suggestions are generated deterministically from missing values, duplicates, and likely type issues."
        )
        for item in cleaning_suggestions:
            st.write(f"- {item}")

chart_suggestions = suggest_chart_prompts(df)
suggestions = suggest_prompts(df)

with theme.window("ask", "Ask a question"):
    if chart_suggestions:
        selected_chart = st.selectbox("Choose a chart prompt", options=chart_suggestions)
    else:
        selected_chart = None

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

    if custom_prompt.strip():
        final_prompt = custom_prompt.strip()
    elif prompt_mode == "Chart suggestions" and selected_chart:
        final_prompt = selected_chart
    else:
        final_prompt = selected_prompt

    st.markdown("#### Final prompt")
    theme.prompt_line(final_prompt)

    with st.container(horizontal=True, vertical_alignment="center"):
        run_clicked = st.button("Run analysis", type="primary")
        show_suggestions = st.button("Show suggestions again")

    if show_suggestions:
        if chart_suggestions:
            st.write("Chart suggestions:")
            for item in chart_suggestions:
                st.write(f"- {item}")
            st.write("Analysis suggestions:")
        for item in suggestions:
            st.write(f"- {item}")

if run_clicked:
    generated_code = None
    with st.spinner("Running analysis..."):
        generated_code = prompt_to_code(final_prompt, df, theme.CHART_CONFIG)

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
            if IN_BROWSER:
                st.error(
                    "The live demo runs the suggested prompts and questions worded like them. "
                    f"For free-form questions, [run the app on your computer]({REPO_URL}) with a local AI model."
                )
            else:
                st.error(
                    "This custom prompt does not match a built-in analysis pattern. Enable the local LLM in the sidebar or use one of the suggested prompts."
                )
            st.stop()

    if generated_code:
        with st.expander("Generated Python code"):
            st.code(generated_code, language="python")

    with theme.result_panel():
        if result["type"] == "text":
            st.markdown("#### Output")
            st.text(result["output"])
        elif result["type"] == "dataframe":
            st.markdown("#### Output Table")
            st.dataframe(result["df"], width="stretch")
            csv_bytes = result["df"].to_csv(index=False).encode("utf-8")
            st.download_button(
                "Download result as CSV",
                data=csv_bytes,
                file_name="result.csv",
                mime="text/csv",
            )
        elif result["type"] == "image":
            st.markdown("#### Output Chart")
            st.image(result["path"], width="stretch")
        else:
            st.write("Unknown result type", result)
