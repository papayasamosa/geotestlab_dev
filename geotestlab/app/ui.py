"""Small shared Streamlit helpers: tab navigation, widget-state guards, formatting."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import date

import numpy as np
import pandas as pd
import streamlit as st

from geotestlab.app.state import K

TAB_DESIGN = "1 · Design groups"
TAB_VALIDATE = "2 · Validate design"
TAB_IMPACT = "3 · Measure impact"
TAB_BAYES = "4 · Bayesian TBR"
TAB_HELP = "Help"
TABS = [TAB_DESIGN, TAB_VALIDATE, TAB_IMPACT, TAB_BAYES, TAB_HELP]


# ---------------------------------------------------------------------------
# Navigation
# ---------------------------------------------------------------------------
def goto(tab: str) -> None:
    st.session_state[K.TABS] = tab


def next_button(label: str, tab: str, key: str) -> None:
    st.button(
        label,
        key=key,
        on_click=goto,
        args=(tab,),
        icon=":material/arrow_forward:",
        icon_position="right",
    )


def need(message: str, tab: str | None = None, key: str | None = None) -> None:
    """Explain what's missing before this step can run, with a shortcut to fix it."""
    st.info(message, icon=":material/info:")
    if tab is not None:
        st.button(
            f"Go to {tab.split('· ')[-1]}",
            key=key or f"need_{tab}",
            on_click=goto,
            args=(tab,),
            icon=":material/arrow_back:",
        )


def page_header(title: str, intro: str, step: str = "") -> None:
    """Which step this is, the page title, and one line on what to do here."""
    with st.container(key="page_head"):
        if step:
            st.caption(step)
        st.markdown(f"## {title}")
        st.markdown(intro)


def card(key: str, title: str | None = None, sub: str | None = None, help: str | None = None):
    """A white card with an optional heading. Use as ``with ui.card("fit", "Title"):``."""
    box = st.container(border=True, key=f"card_{key}")
    if title:
        box.markdown(f"#### {title}", help=help)
    if sub:
        box.caption(sub)
    return box


def kpi_row(key: str):
    """A row of key-number cards: put ``st.metric(..., border=True)`` inside."""
    return st.container(horizontal=True, key=f"kpis_{key}")


def show_flash() -> None:
    for kind, message in st.session_state.pop(K.FLASH, []) or []:
        {"success": st.success, "warning": st.warning, "error": st.error}.get(kind, st.info)(
            message
        )


# ---------------------------------------------------------------------------
# Widget-state guards: make a stored value valid BEFORE its widget is created,
# so a value restored from a design file (or left over from different data)
# can never crash a widget. Each returns the invalid value it replaced, if any.
# ---------------------------------------------------------------------------
def ensure_choice(key: str, options: Sequence, default=None):
    state = st.session_state
    current = state.get(key)
    if current in options:
        return None
    state[key] = default if default in options else (options[0] if options else None)
    return current


def ensure_multi(key: str, options: Sequence) -> list:
    state = st.session_state
    current = list(state.get(key) or [])
    allowed = set(options)
    kept = [v for v in current if v in allowed]
    state[key] = kept
    return [v for v in current if v not in allowed]


def ensure_range(key: str, options: Sequence, default: tuple):
    """Snap a stored (start, end) to the nearest available options."""
    state = st.session_state
    current = state.get(key)
    if not options:
        state.pop(key, None)
        return
    if not current or len(current) != 2:
        state[key] = default
        return
    lo, hi = _nearest(options, current[0]), _nearest(options, current[1])
    if options.index(lo) > options.index(hi):
        lo, hi = hi, lo
    state[key] = (lo, hi)


def _nearest(options: Sequence, value):
    if value in options:
        return value
    try:
        target = pd.Timestamp(value)
        return min(options, key=lambda o: abs(pd.Timestamp(o) - target))
    except (TypeError, ValueError):
        return min(options, key=lambda o: abs(o - value))


def ensure_int(key: str, lo: int, hi: int, default: int) -> None:
    state = st.session_state
    current = state.get(key)
    if not isinstance(current, (int, np.integer)):
        state[key] = int(min(max(default, lo), hi))
    else:
        state[key] = int(min(max(int(current), lo), hi))


def ensure_int_range(key: str, lo: int, hi: int, default: tuple[int, int]) -> None:
    state = st.session_state
    current = state.get(key)
    if not current or len(current) != 2:
        current = default
    a = int(min(max(int(current[0]), lo), hi))
    b = int(min(max(int(current[1]), lo), hi))
    state[key] = (min(a, b), max(a, b))


# ---------------------------------------------------------------------------
# Formatting
# ---------------------------------------------------------------------------
def plural(n: int, word: str) -> str:
    return f"{n} {word}" + ("" if n == 1 else "s")


def fmt_date(value, long: bool = False) -> str:
    if value is None:
        return "—"
    return pd.Timestamp(value).strftime("%d %b %Y" if long else "%d %b %y")


def fmt_range(start, end) -> str:
    return f"{fmt_date(start, True)} – {fmt_date(end, True)}"


def as_date(value) -> date:
    return pd.Timestamp(value).date()


def _valid(v) -> bool:
    try:
        return v is not None and np.isfinite(float(v))
    except (TypeError, ValueError):
        return False


def fmt_pct(v, decimals: int = 1, signed: bool = False) -> str:
    if not _valid(v):
        return "—"
    return f"{float(v):+.{decimals}f}%" if signed else f"{float(v):.{decimals}f}%"


def fmt_num(v, decimals: int = 0, signed: bool = False) -> str:
    if not _valid(v):
        return "—"
    return f"{float(v):+,.{decimals}f}" if signed else f"{float(v):,.{decimals}f}"


# ---------------------------------------------------------------------------
# Status badges — colour always comes with an icon and words
# ---------------------------------------------------------------------------
_RATING = {
    "🟢": ("green", ":material/check_circle:"),
    "🟡": ("orange", ":material/warning:"),
    "🔴": ("red", ":material/error:"),
    "⚪": ("gray", ":material/help:"),
}


def rating_parts(text: str | None) -> tuple[str, str, str]:
    """('High confidence', 'green', icon) from an engine rating like '🟢 High confidence'."""
    if not text:
        return "Not available", "gray", ":material/help:"
    symbol, _, label = str(text).partition(" ")
    colour, icon = _RATING.get(symbol, ("gray", ":material/help:"))
    return (label or str(text)), colour, icon


def rating_badge(text: str | None) -> None:
    label, colour, icon = rating_parts(text)
    st.badge(label, color=colour, icon=icon)


BALANCE = {
    "good": ("Good balance", "green", ":material/check_circle:"),
    "moderate": ("Moderate balance", "orange", ":material/warning:"),
    "poor": ("Poor balance", "red", ":material/error:"),
    "unknown": ("Balance not available", "gray", ":material/help:"),
}


def balance_badge(rating: str) -> None:
    label, colour, icon = BALANCE.get(rating, BALANCE["unknown"])
    st.badge(label, color=colour, icon=icon)


def show_messages(blockers=(), errors=(), warnings=(), title: str = "Model notes") -> None:
    for message in blockers:
        st.error(message)
    for message in errors:
        st.error(message)
    if warnings:
        with st.expander(f"{title} ({len(warnings)})", icon=":material/info:"):
            for message in warnings:
                st.warning(message)
