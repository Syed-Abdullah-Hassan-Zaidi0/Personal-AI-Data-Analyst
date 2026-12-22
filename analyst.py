"""Core analysis engine for the Personal AI Data Analyst app."""

from __future__ import annotations

import io
import os
import re
import shutil
import subprocess
import sys
import tempfile
import textwrap
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

try:
    import duckdb  # noqa: F401  # Optional and intentionally unused for now.
except Exception:
    duckdb = None


ANSI_ESCAPE_RE = re.compile(r"\x1B(?:[@-Z\\-_]|\[[0-?]*[ -/]*[@-~])")
DEFAULT_CHART_CONFIG = {
    "width": 8,
    "height": 4,
    "primary_color": "#1f77b4",
    "secondary_color": "#ff7f0e",
    "histogram_bins": 30,
    "show_grid": True,
    "line_width": 2,
    "marker_size": 60,
    "colormap": "viridis",
}


def _looks_like_csv(raw_bytes: bytes) -> bool:
    try:
        sample = raw_bytes[:1024].decode(errors="ignore")
    except Exception:
        return False
    return "," in sample and "\n" in sample


def load_data(file_or_path: Any) -> pd.DataFrame:
    """
    Accept a path, a Streamlit UploadedFile, or a generic file-like object.
    Return a pandas DataFrame.
    """
    if isinstance(file_or_path, (str, Path)):
        path = Path(file_or_path)
        suffix = path.suffix.lower()
        if suffix == ".csv":
            return pd.read_csv(path)
        if suffix in {".xls", ".xlsx"}:
            return pd.read_excel(path)
        if suffix == ".json":
            return pd.read_json(path)
        return pd.read_csv(path)

    name = getattr(file_or_path, "name", None)
    suffix = Path(name).suffix.lower() if name else None
    raw = file_or_path.read()

    if isinstance(raw, str):
        raw = raw.encode("utf-8")

    buffer = io.BytesIO(raw)

    if suffix == ".csv" or (suffix is None and _looks_like_csv(raw)):
        buffer.seek(0)
        return pd.read_csv(buffer)
    if suffix in {".xls", ".xlsx"}:
        buffer.seek(0)
        return pd.read_excel(buffer)
    if suffix == ".json":
        buffer.seek(0)
        return pd.read_json(buffer)

    buffer.seek(0)
    try:
        return pd.read_csv(buffer)
    except Exception:
        buffer.seek(0)
        return pd.read_json(buffer)


def _detect_column_types(df: pd.DataFrame) -> dict[str, list[str]]:
    numeric = df.select_dtypes(include=[np.number]).columns.tolist()
    datetime_cols: list[str] = []

    for column in df.columns:
        if column in numeric:
            continue
        series = df[column]
        try:
            if np.issubdtype(series.dtype, np.datetime64):
                datetime_cols.append(column)
                continue
        except TypeError:
            pass

        try:
            sample = series.dropna().astype(str).iloc[:20]
            if sample.empty:
                continue
            parsed = pd.to_datetime(sample, errors="coerce")
            threshold = max(1, min(5, len(sample) // 2))
            if parsed.notna().sum() >= threshold:
                datetime_cols.append(column)
        except Exception:
            continue

    categorical = [
        column
        for column in df.columns
        if column not in numeric + datetime_cols and df[column].nunique(dropna=True) <= 50
    ]

    return {
        "numeric": numeric,
        "datetime": datetime_cols,
        "categorical": categorical,
    }


def suggest_cleaning_actions(df: pd.DataFrame, max_suggestions: int = 8) -> list[str]:
    """Return deterministic data cleaning suggestions for the uploaded dataset."""
    suggestions: list[str] = []
    total_rows = max(len(df), 1)

    duplicate_count = int(df.duplicated().sum())
    if duplicate_count:
        suggestions.append(
            f"Remove or review {duplicate_count} duplicate rows ({duplicate_count / total_rows:.1%} of the dataset)."
        )

    missing = df.isna().sum()
    missing_columns = missing[missing > 0].sort_values(ascending=False)
    for column, count in missing_columns.head(3).items():
        suggestions.append(
            f"Handle missing values in '{column}' ({count} rows, {count / total_rows:.1%} missing)."
        )

    placeholder_tokens = {"", "na", "n/a", "null", "none", "-"}
    numeric_columns = set(df.select_dtypes(include=[np.number]).columns)
    for column in df.select_dtypes(include=["object", "string"]).columns:
        series = df[column].dropna().astype(str)
        if series.empty:
            continue

        normalized = series.str.strip().str.lower()
        placeholder_count = int(normalized.isin(placeholder_tokens).sum())
        if placeholder_count:
            suggestions.append(
                f"Standardize placeholder text in '{column}' ({placeholder_count} values like NA, null, or '-')."
            )

        whitespace_count = int((series != series.str.strip()).sum())
        if whitespace_count:
            suggestions.append(
                f"Trim leading or trailing spaces in '{column}' ({whitespace_count} values affected)."
            )

        numeric_like = pd.to_numeric(series.str.replace(",", "", regex=False), errors="coerce")
        numeric_ratio = float(numeric_like.notna().mean()) if not numeric_like.empty else 0.0
        if numeric_ratio >= 0.8 and column not in numeric_columns:
            suggestions.append(
                f"Convert '{column}' to numeric because {numeric_ratio:.0%} of non-null values look numeric."
            )

    detected = _detect_column_types(df)
    for column in detected["datetime"]:
        if not pd.api.types.is_datetime64_any_dtype(df[column]):
            suggestions.append(f"Parse '{column}' into a proper datetime column before time-based analysis.")

    if not suggestions:
        suggestions.append(
            "No obvious cleaning issues detected. Consider validating date parsing, business rules, and outliers before analysis."
        )

    deduped: list[str] = []
    seen: set[str] = set()
    for item in suggestions:
        if item not in seen:
            seen.add(item)
            deduped.append(item)

    return deduped[:max_suggestions]


def suggest_prompts(df: pd.DataFrame, max_suggestions: int = 8) -> list[str]:
    """Return deterministic, ready-to-run analysis prompts for the dataset."""
    types = _detect_column_types(df)
    numeric = types["numeric"]
    datetime_cols = types["datetime"]
    categorical = types["categorical"]

    suggestions: list[str] = []
    suggestions.append(
        "Summarize the dataset in 5 bullet points (rows, columns, missing values, numeric columns, top categorical)."
    )

    if categorical:
        column = categorical[0]
        suggestions.append(f"Show the top 10 counts for the categorical column '{column}'.")

    if numeric:
        suggestions.append(
            "Show summary statistics (count, mean, std, min, 25%, 50%, 75%, max) for numeric columns."
        )
        column = numeric[0]
        suggestions.append(f"Show the top 10 rows sorted by '{column}' descending.")

    if datetime_cols:
        datetime_column = datetime_cols[0]
        suggestions.append(f"Show counts per month using the datetime column '{datetime_column}'.")

    suggestions.append("Find rows that look like anomalies using z-score > 3 on numeric columns and show top 20.")
    return suggestions[:max_suggestions]


def suggest_chart_prompts(df: pd.DataFrame, max_suggestions: int = 6) -> list[str]:
    """Return deterministic chart-focused prompts for the dataset."""
    types = _detect_column_types(df)
    numeric = types["numeric"]
    datetime_cols = types["datetime"]
    categorical = types["categorical"]

    suggestions: list[str] = []

    if datetime_cols and numeric:
        date_column = datetime_cols[0]
        value_column = numeric[0]
        suggestions.append(f"Create a line chart of '{value_column}' over '{date_column}'.")
        suggestions.append(
            f"Create a 10-day moving average line chart of '{value_column}' using '{date_column}'."
        )
        suggestions.append(
            f"Create a time series of monthly sum of '{value_column}' using the datetime column '{date_column}'."
        )

    if numeric:
        suggestions.append(f"Create a histogram of the numeric column '{numeric[0]}'.")

    if len(numeric) >= 2:
        suggestions.append(f"Create a scatter plot comparing '{numeric[0]}' (x) vs '{numeric[1]}' (y).")
        suggestions.append("Show the correlation matrix heatmap for numeric columns.")

    if categorical:
        suggestions.append(f"Create a bar chart of the top 10 counts for the categorical column '{categorical[0]}'.")

    deduped: list[str] = []
    seen: set[str] = set()
    for item in suggestions:
        if item not in seen:
            seen.add(item)
            deduped.append(item)

    return deduped[:max_suggestions]


def _extract_first_quoted_value(text: str) -> str | None:
    match = re.search(r"'([^']+)'", text)
    if match:
        return match.group(1)
    match = re.search(r'"([^"]+)"', text)
    if match:
        return match.group(1)
    return None


def prompt_to_code(prompt: str, df: pd.DataFrame, chart_config: dict[str, Any] | None = None) -> str | None:
    """
    Convert supported prompt patterns into runnable Python code strings.
    Return None for unrecognized prompts so the UI can fall back to the LLM.
    """
    normalized = prompt.strip().lower()
    detected = _detect_column_types(df)
    numeric_columns = detected["numeric"]
    datetime_columns = detected["datetime"]
    chart = _resolve_chart_config(chart_config)
    grid_statement = "plt.grid(True, alpha=0.3)\n" if chart["show_grid"] else ""

    if "last 10 days" in normalized and "table" in normalized:
        date_column = "date" if "date" in df.columns else (datetime_columns[0] if datetime_columns else None)
        value_column = "price" if "price" in df.columns else (numeric_columns[0] if numeric_columns else None)
        if date_column:
            if value_column:
                return textwrap.dedent(
                    f"""
                    temp = df.copy()
                    temp[{date_column!r}] = pd.to_datetime(temp[{date_column!r}], errors="coerce")
                    temp = temp.dropna(subset=[{date_column!r}]).sort_values({date_column!r})
                    result = temp.tail(10)[[{date_column!r}, {value_column!r}]].reset_index(drop=True)
                    """
                )
            return textwrap.dedent(
                f"""
                temp = df.copy()
                temp[{date_column!r}] = pd.to_datetime(temp[{date_column!r}], errors="coerce")
                temp = temp.dropna(subset=[{date_column!r}]).sort_values({date_column!r})
                result = temp.tail(10).reset_index(drop=True)
                """
            )

    if "moving average" in normalized:
        date_column = "date" if "date" in df.columns else (datetime_columns[0] if datetime_columns else None)
        value_column = "price" if "price" in df.columns else (numeric_columns[0] if numeric_columns else None)
        window_match = re.search(r"(\d+)[-\s]*day", normalized)
        window = int(window_match.group(1)) if window_match else 10
        wants_chart = any(term in normalized for term in ("chart", "plot", "line"))

        if date_column and value_column:
            if wants_chart:
                return textwrap.dedent(
                    f"""
                    temp = df.copy()
                    temp[{date_column!r}] = pd.to_datetime(temp[{date_column!r}], errors="coerce")
                    temp[{value_column!r}] = pd.to_numeric(temp[{value_column!r}], errors="coerce")
                    temp = temp.dropna(subset=[{date_column!r}, {value_column!r}]).sort_values({date_column!r})
                    temp['moving_average_{window}d'] = temp[{value_column!r}].rolling(window={window}, min_periods={window}).mean()
                    plt.figure(figsize=({chart["width"]}, {chart["height"]}))
                    plt.plot(temp[{date_column!r}], temp[{value_column!r}], label={value_column!r}, alpha=0.5, color={chart["primary_color"]!r})
                    plt.plot(
                        temp[{date_column!r}],
                        temp['moving_average_{window}d'],
                        label='moving average',
                        linewidth={chart["line_width"]},
                        color={chart["secondary_color"]!r}
                    )
                    plt.title('{window}-Day Moving Average of {value_column}')
                    plt.xlabel({date_column!r})
                    plt.ylabel({value_column!r})
                    {grid_statement.rstrip()}
                    plt.legend()
                    plt.tight_layout()
                    """
                )
            return textwrap.dedent(
                f"""
                temp = df.copy()
                temp[{date_column!r}] = pd.to_datetime(temp[{date_column!r}], errors="coerce")
                temp[{value_column!r}] = pd.to_numeric(temp[{value_column!r}], errors="coerce")
                temp = temp.dropna(subset=[{date_column!r}, {value_column!r}]).sort_values({date_column!r})
                temp['moving_average_{window}d'] = temp[{value_column!r}].rolling(window={window}, min_periods={window}).mean()
                result = temp[[{date_column!r}, {value_column!r}, 'moving_average_{window}d']].reset_index(drop=True)
                """
            )

    if "line chart of" in normalized and "over" in normalized:
        match = re.search(r"line chart of '([^']+)' over '([^']+)'", prompt, re.IGNORECASE)
        if match:
            value_column, date_column = match.group(1), match.group(2)
            return textwrap.dedent(
                f"""
                temp = df.copy()
                temp[{date_column!r}] = pd.to_datetime(temp[{date_column!r}], errors="coerce")
                temp[{value_column!r}] = pd.to_numeric(temp[{value_column!r}], errors="coerce")
                temp = temp.dropna(subset=[{date_column!r}, {value_column!r}]).sort_values({date_column!r})
                plt.figure(figsize=({chart["width"]}, {chart["height"]}))
                plt.plot(
                    temp[{date_column!r}],
                    temp[{value_column!r}],
                    color={chart["primary_color"]!r},
                    linewidth={chart["line_width"]}
                )
                plt.title('{value_column} over {date_column}')
                plt.xlabel({date_column!r})
                plt.ylabel({value_column!r})
                {grid_statement.rstrip()}
                plt.tight_layout()
                """
            )

    if "bar chart of the top 10 counts for the categorical column" in normalized:
        column = _extract_first_quoted_value(prompt)
        if column:
            return textwrap.dedent(
                f"""
                counts = df[{column!r}].value_counts(dropna=False).head(10)
                plt.figure(figsize=({chart["width"]}, {chart["height"]}))
                counts.plot(kind='bar', color={chart["primary_color"]!r})
                plt.title('Top 10 counts for {column}')
                plt.xlabel({column!r})
                plt.ylabel('Count')
                {grid_statement.rstrip()}
                plt.tight_layout()
                """
            )

    if normalized.startswith("summarize the dataset"):
        return textwrap.dedent(
            """
            info = []
            info.append(f"Rows: {len(df)}, Columns: {len(df.columns)}")
            info.append("Column types: " + ", ".join([f"{c}:{str(df[c].dtype)[:10]}" for c in df.columns[:10]]))
            missing = df.isnull().sum().sort_values(ascending=False).head(10)
            top_missing = [f"{idx}:{val}" for idx, val in missing.items() if val > 0]
            info.append("Top missing: " + (", ".join(top_missing) if top_missing else "None"))
            numeric = df.select_dtypes(include=["number"]).columns.tolist()
            info.append(f"Numeric columns count: {len(numeric)}")
            top_categorical = [
                c for c in df.columns
                if c not in numeric and df[c].nunique(dropna=True) <= 50
            ][:3]
            info.append("Top categorical candidates: " + (", ".join(top_categorical) if top_categorical else "None"))
            result = "\\n".join(["- " + line for line in info[:5]])
            """
        )

    if ("top 10 counts for the categorical column" in normalized or "top 10 counts" in normalized) and (
        "'" in prompt or '"' in prompt
    ):
        column = _extract_first_quoted_value(prompt)
        if column:
            return textwrap.dedent(
                f"""
                result = df[{column!r}].value_counts(dropna=False).head(10).reset_index()
                result.columns = ["value", "count"]
                """
            )

    if "summary statistics" in normalized or "describe" in normalized:
        return textwrap.dedent(
            """
            result = df.select_dtypes(include=["number"]).describe().T
            """
        )

    if "histogram of the numeric column" in normalized:
        column = _extract_first_quoted_value(prompt)
        if column:
            return textwrap.dedent(
                f"""
                plt.figure(figsize=({chart["width"]}, {chart["height"]}))
                df[{column!r}].dropna().astype(float).hist(
                    bins={chart["histogram_bins"]},
                    color={chart["primary_color"]!r},
                    edgecolor="white"
                )
                plt.title("Histogram of {column}")
                plt.xlabel({column!r})
                plt.ylabel("Count")
                {grid_statement.rstrip()}
                plt.tight_layout()
                """
            )

    if "scatter plot comparing" in normalized and "vs" in normalized:
        match = re.search(r"'([^']+)' \(x\) vs '([^']+)' \(y\)", prompt)
        if match:
            x_column, y_column = match.group(1), match.group(2)
            return textwrap.dedent(
                f"""
                plt.figure(figsize=({chart["width"]}, {chart["height"]}))
                df.plot.scatter(
                    x={x_column!r},
                    y={y_column!r},
                    alpha=0.7,
                    color={chart["primary_color"]!r},
                    s={chart["marker_size"]}
                )
                plt.title("{y_column} vs {x_column}")
                {grid_statement.rstrip()}
                plt.tight_layout()
                """
            )

    if normalized.startswith("show the top 10 rows sorted by"):
        match = re.search(r"by '([^']+)'", prompt)
        if match:
            column = match.group(1)
            return textwrap.dedent(
                f"""
                result = df.sort_values({column!r}, ascending=False).head(10).reset_index(drop=True)
                """
            )

    if "monthly sum" in normalized and "using the datetime column" in normalized:
        match = re.search(r"sum of '([^']+)' using the datetime column '([^']+)'", prompt)
        if match:
            agg_column, datetime_column = match.group(1), match.group(2)
            if "time series" in normalized or "chart" in normalized or "plot" in normalized:
                return textwrap.dedent(
                    f"""
                    temp = df.copy()
                    temp[{datetime_column!r}] = pd.to_datetime(temp[{datetime_column!r}], errors="coerce")
                    temp[{agg_column!r}] = pd.to_numeric(temp[{agg_column!r}], errors="coerce")
                    temp = temp.dropna(subset=[{datetime_column!r}, {agg_column!r}])
                    monthly = temp.set_index({datetime_column!r}).resample("ME")[{agg_column!r}].sum().reset_index()
                    plt.figure(figsize=({chart["width"]}, {chart["height"]}))
                    plt.plot(
                        monthly[{datetime_column!r}],
                        monthly[{agg_column!r}],
                        color={chart["primary_color"]!r},
                        linewidth={chart["line_width"]}
                    )
                    plt.title('Monthly sum of {agg_column}')
                    plt.xlabel({datetime_column!r})
                    plt.ylabel({agg_column!r})
                    {grid_statement.rstrip()}
                    plt.tight_layout()
                    """
                )
            return textwrap.dedent(
                f"""
                temp = df.copy()
                temp[{datetime_column!r}] = pd.to_datetime(temp[{datetime_column!r}], errors="coerce")
                temp = temp.dropna(subset=[{datetime_column!r}])
                result = temp.set_index({datetime_column!r}).resample("ME")[{agg_column!r}].sum().reset_index()
                """
            )

    if "counts per month using the datetime column" in normalized:
        match = re.search(r"datetime column '([^']+)'", prompt)
        if match:
            datetime_column = match.group(1)
            return textwrap.dedent(
                f"""
                temp = df.copy()
                temp[{datetime_column!r}] = pd.to_datetime(temp[{datetime_column!r}], errors="coerce")
                temp = temp.dropna(subset=[{datetime_column!r}])
                result = temp.set_index({datetime_column!r}).resample("ME").size().reset_index(name="count")
                """
            )

    if "correlation matrix heatmap" in normalized or "correlation heatmap" in normalized:
        return textwrap.dedent(
            f"""
            corr = df.select_dtypes(include=["number"]).corr()
            plt.figure(figsize=({chart["width"]}, {max(chart["height"], 5)}))
            plt.imshow(corr, cmap={chart["colormap"]!r}, aspect="auto")
            plt.colorbar()
            plt.xticks(range(len(corr.columns)), corr.columns, rotation=90)
            plt.yticks(range(len(corr.columns)), corr.columns)
            plt.title("Correlation Matrix")
            plt.tight_layout()
            """
        )

    if "anomalies" in normalized and "z-score" in normalized:
        return textwrap.dedent(
            """
            from scipy import stats

            numeric_df = df.select_dtypes(include=["number"]).dropna()
            if numeric_df.empty:
                result = pd.DataFrame()
            else:
                z_scores = np.abs(stats.zscore(numeric_df, nan_policy="omit"))
                if getattr(z_scores, "ndim", 1) == 1:
                    mask = z_scores > 3
                else:
                    mask = (z_scores > 3).any(axis=1)
                matching_index = numeric_df.index[mask]
                result = df.loc[matching_index].head(20).reset_index(drop=True)
            """
        )

    return None


def run_code(df: pd.DataFrame, code: str) -> dict[str, Any]:
    """
    Execute code against the provided DataFrame and normalize the result.

    Conventions:
    - If code sets `result` to a DataFrame, return a dataframe payload.
    - If code sets `result` to a string or scalar, return a text payload.
    - If matplotlib creates a figure, save it to a temporary PNG and return an image payload.
    """
    local_ns = {"pd": pd, "np": np, "df": df, "plt": plt}

    old_stdout = sys.stdout
    stdout_buffer = io.StringIO()
    sys.stdout = stdout_buffer

    try:
        plt.close("all")
        exec(code, {}, local_ns)

        figure_numbers = plt.get_fignums()
        if figure_numbers:
            with tempfile.NamedTemporaryFile(delete=False, suffix=".png") as tmp:
                plt.savefig(tmp.name, bbox_inches="tight", dpi=150)
                plt.close("all")
                return {"type": "image", "path": tmp.name}

        if "result" in local_ns:
            result = local_ns["result"]
            if isinstance(result, pd.DataFrame):
                return {"type": "dataframe", "df": result}
            return {"type": "text", "output": str(result)}

        output = stdout_buffer.getvalue().strip()
        if output:
            return {"type": "text", "output": output}

        return {"type": "text", "output": "Execution finished. No result produced."}
    except Exception as exc:
        return {"type": "text", "output": f"Execution error: {exc}"}
    finally:
        plt.close("all")
        sys.stdout = old_stdout


def ask_llm(prompt: str, model: str = "llama3.1", timeout: int = 180) -> str:
    """
    Send the prompt to a local Ollama model and return its stdout text.

    The model is expected to return Python code inside a ```python block.
    """
    ollama_path = find_ollama_executable()
    if not ollama_path:
        return "[LLM-missing] Ollama was not found on PATH or in the default Windows install location."
    if not ollama_model_exists(model):
        return f"[LLM-model-missing] The Ollama model '{model}' is not installed locally. Run `ollama pull {model}` first."

    try:
        process = subprocess.run(
            [ollama_path, "run", model],
            input=prompt.encode("utf-8"),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env=_resolved_ollama_env(),
            timeout=timeout,
        )
        stdout = _sanitize_terminal_output(process.stdout.decode("utf-8", errors="replace"))
        stderr = _sanitize_terminal_output(process.stderr.decode("utf-8", errors="replace"))
        combined = "\n".join(part for part in (stdout, stderr) if part).strip()
        lowered = combined.lower()
        if "upgrade in progress" in lowered:
            return "[LLM-unavailable] Ollama is installed, but the Windows installer is still finalizing. Finish the installation and try again."
        if "could not connect to a running ollama instance" in lowered:
            return "[LLM-unavailable] Ollama is installed, but the local service is not running. Launch the Ollama app or run `ollama serve` and try again."
        if "requires more system memory" in lowered:
            return f"[LLM-memory] {combined}"
        if not stdout and stderr:
            return f"[LLM-error] {stderr}"
        return stdout
    except FileNotFoundError:
        return "[LLM-missing] ollama not found on PATH."
    except Exception as exc:
        return f"[LLM-failed] {exc}"


def extract_python_code(text: str) -> str | None:
    """Extract the first Python code fence from a model response."""
    text = _sanitize_terminal_output(text)
    if "```python" in text:
        return text.split("```python", 1)[1].split("```", 1)[0].strip()
    if "```" in text:
        return text.split("```", 1)[1].split("```", 1)[0].strip()
    return None


def _sanitize_terminal_output(text: str) -> str:
    """Remove ANSI escape codes and other non-printable terminal control characters."""
    cleaned = ANSI_ESCAPE_RE.sub("", text)
    cleaned = cleaned.replace("\r", "")
    cleaned = "".join(ch for ch in cleaned if ch in {"\n", "\t"} or ord(ch) >= 32)
    return cleaned.strip()


def find_ollama_executable() -> str | None:
    """Locate the Ollama CLI on PATH or in common Windows install locations."""
    candidates: list[Path] = []

    env_path = os.environ.get("OLLAMA_PATH")
    if env_path:
        candidates.append(Path(env_path))

    which_result = shutil.which("ollama")
    if which_result:
        candidates.append(Path(which_result))

    local_appdata = os.environ.get("LOCALAPPDATA")
    if local_appdata:
        candidates.append(Path(local_appdata) / "Programs" / "Ollama" / "ollama.exe")

    for candidate in candidates:
        if candidate.exists():
            return str(candidate)

    return None


def get_ollama_status(timeout: int = 10) -> dict[str, str | bool | None]:
    """Return lightweight Ollama installation and readiness information."""
    ollama_path = find_ollama_executable()
    if not ollama_path:
        return {
            "installed": False,
            "ready": False,
            "path": None,
            "message": "Ollama is not installed or is not available in the default Windows install location.",
        }

    try:
        process = subprocess.run(
            [ollama_path, "--version"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env=_resolved_ollama_env(),
            timeout=timeout,
        )
        stdout = process.stdout.decode("utf-8", errors="replace").strip()
        stderr = process.stderr.decode("utf-8", errors="replace").strip()
        combined = "\n".join(part for part in (stdout, stderr) if part).strip()
        lowered = combined.lower()

        if "upgrade in progress" in lowered:
            return {
                "installed": True,
                "ready": False,
                "path": ollama_path,
                "message": "Ollama is installed, but the Windows installer is still finishing.",
            }

        if "could not connect to a running ollama instance" in lowered:
            return {
                "installed": True,
                "ready": False,
                "path": ollama_path,
                "message": "Ollama is installed, but the local service is not running yet.",
            }

        return {
            "installed": True,
            "ready": True,
            "path": ollama_path,
            "message": stdout or stderr or "Ollama is available.",
        }
    except Exception as exc:
        return {
            "installed": True,
            "ready": False,
            "path": ollama_path,
            "message": f"Unable to check Ollama status: {exc}",
        }


def list_ollama_models(timeout: int = 20) -> list[str]:
    """Return locally installed Ollama model names."""
    ollama_path = find_ollama_executable()
    if not ollama_path:
        return []

    try:
        process = subprocess.run(
            [ollama_path, "list"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env=_resolved_ollama_env(),
            timeout=timeout,
        )
        stdout = process.stdout.decode("utf-8", errors="replace")
        models: list[str] = []
        for line in stdout.splitlines()[1:]:
            stripped = line.strip()
            if not stripped:
                continue
            name = stripped.split()[0]
            if name:
                models.append(name)
        return models
    except Exception:
        return []


def ollama_model_exists(model: str, timeout: int = 20) -> bool:
    """Check whether a model name or tag is already available locally."""
    normalized = model.strip().lower()
    available = [item.lower() for item in list_ollama_models(timeout=timeout)]

    if normalized in available:
        return True

    if ":" not in normalized and f"{normalized}:latest" in available:
        return True

    if normalized.endswith(":latest") and normalized[:-7] in available:
        return True

    return False


def _default_ollama_models_dir() -> Path:
    return Path.home() / ".ollama" / "models"


def _resolve_chart_config(chart_config: dict[str, Any] | None = None) -> dict[str, Any]:
    """Merge provided chart settings with deterministic defaults."""
    resolved = dict(DEFAULT_CHART_CONFIG)
    if not chart_config:
        return resolved

    for key in resolved:
        if key in chart_config and chart_config[key] is not None:
            resolved[key] = chart_config[key]

    return resolved


def _models_dir_has_registered_models(path: Path) -> bool:
    manifests_dir = path / "manifests"
    if not manifests_dir.exists():
        return False
    return any(item.is_file() for item in manifests_dir.rglob("*"))


def _resolved_ollama_env() -> dict[str, str]:
    """
    Build a subprocess environment that prefers the configured models path,
    but falls back to the default ~/.ollama/models location if that is where
    the actual installed models live.
    """
    env = os.environ.copy()
    configured_value = env.get("OLLAMA_MODELS")
    if not configured_value:
        return env

    configured_path = Path(configured_value)
    default_path = _default_ollama_models_dir()

    configured_has_models = _models_dir_has_registered_models(configured_path)
    default_has_models = _models_dir_has_registered_models(default_path)

    if not configured_has_models and default_has_models:
        env.pop("OLLAMA_MODELS", None)

    return env


def validate_python_code(code: str) -> str | None:
    """Return a readable syntax error message if generated code is invalid."""
    try:
        compile(code, "<generated>", "exec")
        return None
    except SyntaxError as exc:
        line = (exc.text or "").strip()
        details = f"{exc.msg} (line {exc.lineno})"
        if line:
            return f"{details}: {line}"
        return details
