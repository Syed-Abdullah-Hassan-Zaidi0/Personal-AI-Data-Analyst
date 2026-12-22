# Personal AI Data Analyst

**[Try the live demo](https://syed-abdullah-hassan-zaidi0.github.io/Personal-AI-Data-Analyst/)**

![Personal AI Data Analyst](docs/preview.jpg)

The live demo runs Python inside the visitor's browser, so uploaded files stay on their device. It has sample data and all the suggested prompts. Free-form questions with a local Ollama model need the app on your own computer.

A Streamlit app that lets you upload flat files, get deterministic analysis suggestions, and optionally use a local Ollama model to translate custom natural-language questions into Python code that runs against a pandas DataFrame.

## Features

- Load CSV, Excel, and JSON files.
- Detect numeric, categorical, and datetime-like columns.
- Suggest useful analyses without any LLM dependency.
- Show dedicated chart suggestions for chart-friendly datasets.
- Show deterministic data cleaning suggestions for missing values, duplicates, placeholders, and type issues.
- Convert supported prompts into trusted Python code.
- Run generated code and return text, tables, or charts.
- Optionally use a local Ollama model for custom prompts.
- Auto-detect the default Windows Ollama install path even if `ollama` is not yet on `PATH`.

## Project Files

- `app.py`: Streamlit interface.
- `analyst.py`: data loading, prompt suggestions, prompt-to-code translation, execution engine, and Ollama connector.
- `theme.py`, `theme.css`: the futuristic look (page styles, animations, chart colors).
- `.streamlit/config.toml`, `static/`: Streamlit theme and fonts.
- `sample_sales.csv`: simulated sales data for trying the app.
- `index.html`: the live demo page. It runs the same files in the browser with [stlite](https://github.com/whitphx/stlite).
- `requirements.txt`: Python dependencies.

## Install

```powershell
py -3 -m pip install -r requirements.txt
```

If you want local LLM support for custom prompts, install Ollama and pull a model such as:

```powershell
ollama pull llama3.2:1b
```

## Run

```powershell
py -3 -m streamlit run app.py
```

Or on Windows, use the helper launcher:

```powershell
.\run_app.ps1
```

## Example Questions

- `Summarize the dataset in 5 bullet points (rows, columns, missing values, numeric columns, top categorical).`
- `Show the top 10 counts for the categorical column 'Category'.`
- `Create a histogram of the numeric column 'Sales'.`
- `Create a scatter plot comparing 'Sales' (x) vs 'Profit' (y).`
- `Find rows that look like anomalies using z-score > 3 on numeric columns and show top 20.`

## Notes

- Built-in prompts work without any local LLM installed.
- Custom prompts require enabling the Ollama option in the sidebar.
- On Windows, the app will also look for `C:\Users\<you>\AppData\Local\Programs\Ollama\ollama.exe` automatically.
- The execution model is intended for local experimentation with your own data.
