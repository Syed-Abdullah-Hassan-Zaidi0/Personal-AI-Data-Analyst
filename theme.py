"""Futuristic look for the app: page styles, horizon with data skyline, panels and chart colors."""

from __future__ import annotations

from html import escape
from pathlib import Path

import matplotlib as mpl
import numpy as np
import pandas as pd
import streamlit as st
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap

HERE = Path(__file__).parent
TOWERS = 56

# Passed to prompt_to_code() so built-in charts match the page.
CHART_CONFIG = {
    "width": 9,
    "height": 4.6,
    "primary_color": "#6FF2FF",
    "secondary_color": "#FF6F91",
    "line_width": 2.4,
    "marker_size": 42,
    "colormap": "future",
}


def _style_charts() -> None:
    """Set matplotlib defaults. These also apply to charts written by the local LLM."""
    mpl.use("Agg")
    for font in (HERE / "static").glob("*.ttf"):
        font_manager.fontManager.addfont(str(font))
    mpl.colormaps.register(
        LinearSegmentedColormap.from_list("future", ["#2C1F75", "#6A4BE0", "#FF6F91", "#FFE27A"]),
        force=True,
    )
    mpl.rcParams.update(
        {
            "font.family": ["Chakra Petch", "DejaVu Sans"],
            "font.size": 12,
            "figure.facecolor": "#1B124F",
            "axes.facecolor": "#1B124F",
            "axes.edgecolor": "#6C5FC7",
            "axes.linewidth": 1.2,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.axisbelow": True,
            "axes.titlesize": 16,
            "axes.titlecolor": "#FFFFFF",
            "axes.titlelocation": "left",
            "axes.titlepad": 14,
            "axes.labelcolor": "#C9C0F5",
            "axes.prop_cycle": mpl.cycler(color=["#6FF2FF", "#FF6F91", "#FFE27A", "#A58BFF", "#6DFFB0"]),
            "text.color": "#F3F0FF",
            "xtick.color": "#C9C0F5",
            "ytick.color": "#C9C0F5",
            "grid.color": "#8F83E0",
            "legend.frameon": False,
            "image.cmap": "future",
        }
    )


def apply() -> None:
    """Load the page styles and chart defaults. Call once, right after set_page_config."""
    st.html(f"<style>{(HERE / 'theme.css').read_text(encoding='utf-8')}</style>")
    _style_charts()


def skyline_from(df: pd.DataFrame, file_name: str) -> dict | None:
    """Turn the first numeric column into tower heights: the average of each slice of rows, in file order."""
    for column in df.select_dtypes(include="number").columns:
        values = df[column].replace([np.inf, -np.inf], np.nan).dropna().to_numpy(dtype=float)
        if len(values) < 2 or values.min() == values.max():
            continue
        slices = np.array_split(values, min(TOWERS, len(values)))
        means = np.array([part.mean() for part in slices])
        spread = (means.max() - means.min()) or 1
        heights = 12 + 88 * (means - means.min()) / spread
        return {"heights": heights.round().astype(int).tolist(), "note": f"Skyline built from {column} in {file_name}"}
    return None


def horizon(slot, title: str, text: str, skyline: dict | None) -> None:
    """Draw the page header. Without data, the towers follow a fixed wave."""
    if skyline is None:
        x = np.linspace(0, 9, TOWERS)
        wave = 45 + 26 * np.sin(x) + 18 * np.sin(2.7 * x + 1)
        skyline = {"heights": wave.round().astype(int).tolist(), "note": ""}
    towers = "".join(f'<b style="--h:{h};--i:{i}"></b>' for i, h in enumerate(skyline["heights"]))
    slot.html(
        '<div class="hero"><div class="stars"></div><div class="stars"></div>'
        f'<div class="skyline" aria-hidden="true">{towers}</div><div class="sweep"></div>'
        '<div class="floor"><div class="grid"></div></div>'
        f'<div class="title"><h1>{escape(title)}</h1><p>{escape(text)}</p></div>'
        f'<p class="source">{escape(skyline["note"])}</p></div>'
    )


def window(name: str, title: str):
    """Return a container drawn as a panel with a title."""
    box = st.container(key=f"win_{name}")
    box.html(f'<div class="panel-title">{escape(title)}</div>')
    return box


def result_panel():
    """Return the result container. A new key for every run makes its animation play again."""
    st.session_state["run_count"] = st.session_state.get("run_count", 0) + 1
    return st.container(key=f"result_{st.session_state['run_count']}")


def prompt_line(text: str) -> None:
    st.html(f'<div class="prompt-line">{escape(text)}</div>')
