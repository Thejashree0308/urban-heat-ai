"""Page chrome and reusable visual elements for the dashboard foundation.

The palette is deliberately restrained and professional: a dark charcoal/deep
navy sidebar, light neutral page background, white cards, and teal / green /
amber accents.  Typography favours readability over decoration, and no emojis
or fake data are used.

Pages call :func:`setup_page` first, then the helpers below.  All helpers are
backward compatible with the Phase 9 pages.
"""

from __future__ import annotations

import html
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterable, Iterator, Mapping

import streamlit as st

CSS = """
<style>
:root {
  --uh-ink: #0f172a;
  --uh-muted: #5b6779;
  --uh-subtle: #8a94a6;
  --uh-line: #e2e8f0;
  --uh-paper: #ffffff;
  --uh-card: #ffffff;
  --uh-navy: #0f172a;
  --uh-navy-2: #172033;
  --uh-sidebar-line: #1e293b;
  --uh-teal: #0f766e;
  --uh-teal-soft: #ccfbf1;
  --uh-green: #15803d;
  --uh-green-soft: #dcfce7;
  --uh-amber: #b45309;
  --uh-amber-soft: #fef3c7;
  --uh-accent: #0f766e;
}

html, body, [class*="css"] {
  font-family: "Segoe UI", Inter, system-ui, -apple-system, sans-serif;
}

.stApp {
  background: var(--uh-paper);
}

.block-container {
  padding-top: 1.6rem;
  padding-bottom: 3rem;
  max-width: 1280px;
}

/* ---------- sidebar: dark charcoal / deep navy ---------- */
[data-testid="stSidebar"] {
  background: linear-gradient(180deg, #0f172a 0%, #111827 100%);
  border-right: 1px solid var(--uh-sidebar-line);
}
[data-testid="stSidebar"] .block-container {
  padding-top: 1.2rem;
}
[data-testid="stSidebar"] h1,
[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3,
[data-testid="stSidebar"] h4,
[data-testid="stSidebar"] strong,
[data-testid="stSidebar"] p,
[data-testid="stSidebar"] li,
[data-testid="stSidebar"] span,
[data-testid="stSidebar"] label {
  color: #e2e8f0;
}
[data-testid="stSidebar"] [data-testid="stCaptionContainer"],
[data-testid="stSidebar"] [data-testid="stCaptionContainer"] p,
[data-testid="stSidebar"] small {
  color: #94a3b8 !important;
}
[data-testid="stSidebar"] a {
  color: #cbd5e1 !important;
  border-radius: 8px;
}
[data-testid="stSidebar"] a:hover {
  color: #ffffff !important;
  background: rgba(148, 163, 184, 0.12);
}
[data-testid="stSidebar"] a[aria-current="page"] {
  background: rgba(15, 118, 110, 0.38);
  color: #ffffff !important;
}
[data-testid="stSidebar"] hr {
  border-color: var(--uh-sidebar-line) !important;
}
[data-testid="stSidebar"] .stButton button {
  background: rgba(255, 255, 255, 0.06);
  color: #e2e8f0;
  border-color: rgba(255, 255, 255, 0.14);
}

h1, h2, h3 {
  color: var(--uh-ink);
  letter-spacing: -0.015em;
}

p, li, label, span {
  color: var(--uh-ink);
}

a { color: var(--uh-accent) !important; }

hr { border-color: var(--uh-line) !important; }

/* ---------- hero ---------- */
.uh-hero {
  background:
    radial-gradient(900px 240px at 92% -20%, rgba(15,118,110,0.34), transparent 62%),
    linear-gradient(135deg, #0f172a 0%, #172033 58%, #1e293b 100%);
  border-radius: 16px;
  padding: 32px 36px 28px 36px;
  color: #f8fafc;
  margin-bottom: 22px;
  border: 1px solid #1e293b;
  box-shadow: 0 14px 32px rgba(15,23,42,0.16);
}
.uh-eyebrow {
  font-size: 0.72rem;
  letter-spacing: 0.19em;
  text-transform: uppercase;
  color: #99f6e4;
  font-weight: 700;
  margin-bottom: 10px;
}
.uh-hero h1 {
  color: #ffffff;
  font-size: 2.25rem;
  line-height: 1.1;
  margin: 0 0 10px 0;
  font-weight: 700;
}
.uh-hero p {
  color: #cbd5e1;
  font-size: 1rem;
  max-width: 780px;
  margin: 0 0 18px 0;
  line-height: 1.58;
}
.uh-chips { display: flex; flex-wrap: wrap; gap: 8px; }
.uh-chip {
  background: rgba(255,255,255,0.07);
  border: 1px solid rgba(226,232,240,0.18);
  color: #e2e8f0;
  border-radius: 999px;
  padding: 5px 12px;
  font-size: 0.77rem;
  letter-spacing: 0.01em;
}

/* ---------- KPI cards ---------- */
.uh-kpi-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(min(155px, 100%), 1fr)); gap: 18px; margin: 4px 0 18px; }
.uh-kpi { padding: 4px 0; min-width: 0; overflow-wrap: anywhere; }
.uh-kpi-label {
  display: block;
  font-size: 0.68rem;
  letter-spacing: 0.085em;
  text-transform: uppercase;
  color: var(--uh-muted);
  font-weight: 700;
  margin-bottom: 5px;
}
.uh-kpi-value {
  display: block;
  font-size: 1.52rem;
  font-weight: 700;
  color: var(--uh-ink);
  line-height: 1.14;
}
.uh-kpi-note {
  display: block;
  font-size: 0.74rem;
  color: var(--uh-muted);
  margin-top: 5px;
  line-height: 1.35;
}

/* ---------- page header ---------- */
.uh-page-head {
  margin: 2px 0 18px 0;
  padding-bottom: 12px;
  border-bottom: 1px solid var(--uh-line);
}
.uh-page-head h1 {
  font-size: 1.8rem;
  margin: 0 0 5px 0;
  font-weight: 700;
}
.uh-page-head p {
  color: var(--uh-muted);
  margin: 0;
  font-size: 0.95rem;
  max-width: 900px;
  line-height: 1.52;
}

/* ---------- map legend ---------- */
.uh-legend {
  display: flex;
  align-items: center;
  gap: 10px;
  font-size: 0.74rem;
  color: var(--uh-muted);
  margin: 6px 2px 0 2px;
}
.uh-gradient {
  flex: 1;
  height: 10px;
  border-radius: 999px;
  border: 1px solid var(--uh-line);
}
.uh-legend-chip {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  margin-right: 12px;
  font-size: 0.76rem;
  color: var(--uh-muted);
}
.uh-swatch {
  width: 11px;
  height: 11px;
  border-radius: 999px;
  border: 1px solid rgba(15,23,42,0.22);
}

/* ---------- section heading ---------- */
.uh-section {
  margin: 10px 0 6px 0;
  padding-left: 12px;
  border-left: 4px solid var(--uh-teal);
}
.uh-section h3 {
  margin: 0;
  font-size: 1.14rem;
  font-weight: 700;
}
.uh-section span {
  display: block;
  margin-top: 2px;
  color: var(--uh-muted);
  font-size: 0.86rem;
  line-height: 1.45;
}

/* ---------- callouts and states ---------- */
.uh-note { color: var(--uh-ink); line-height: 1.55; font-size: .92rem; margin: 5px 0; }

.uh-note strong { color: inherit; }
.uh-note p { color: inherit; margin: 0; }

.uh-state { margin: 6px 0; }
.uh-state h4 {
  margin: 0 0 5px 0;
  font-size: 0.98rem;
  font-weight: 700;
  color: var(--uh-ink);
}
.uh-state p {
  margin: 0 0 6px 0;
  font-size: 0.89rem;
  line-height: 1.5;
  color: var(--uh-muted);
}
.uh-state p:last-child { margin-bottom: 0; }
.uh-state ul {
  margin: 6px 0 4px 0;
  padding-left: 1.15rem;
  color: var(--uh-muted);
  font-size: 0.87rem;
  line-height: 1.5;
}


.uh-state.error h4 { color: #991b1b; }


.uh-state.placeholder h4 { color: #0f172a; }


.uh-caption {
  font-size: 0.76rem;
  color: var(--uh-muted);
  line-height: 1.45;
  margin: 2px 0 8px 0;
}

.uh-footer {
  margin-top: 36px;
  padding-top: 14px;
  border-top: 1px solid var(--uh-line);
  font-size: 0.75rem;
  color: var(--uh-subtle);
  line-height: 1.5;
}

/* ---------- sidebar brand ---------- */
.uh-brand {
  padding: 2px 0 14px 0;
  border-bottom: 1px solid var(--uh-sidebar-line);
  margin-bottom: 12px;
}
.uh-brand b {
  font-size: 1.02rem;
  color: #f8fafc;
  letter-spacing: -0.01em;
}
.uh-brand span {
  display: block;
  font-size: 0.69rem;
  text-transform: uppercase;
  letter-spacing: 0.13em;
  color: #5eead4;
  font-weight: 700;
  margin-bottom: 3px;
}

/* ---------- badges ---------- */
.uh-badge { font-weight: 600; color: var(--uh-muted); font-size: .85rem; }

/* ---------- provenance line ---------- */
.uh-provenance { margin: 4px 0; font-size: .82rem; color: var(--uh-muted); line-height: 1.5; }
.uh-provenance strong { color: var(--uh-ink); }

/* ---------- chart container ---------- */
.uh-chart-title {
  font-size: 0.82rem;
  font-weight: 700;
  color: var(--uh-ink);
  margin: 0 0 4px 0;
  letter-spacing: 0.01em;
}
[data-testid="stVerticalBlockBorderWrapper"] { background: transparent; }

/* ---------- misc ---------- */
.uh-tag { font-size: .85rem; color: var(--uh-muted); }
.uh-strong { color: var(--uh-ink); font-weight: 700; }
[data-testid="stDataFrame"] { border: 1px solid var(--uh-line); border-radius: 10px; }
[data-testid="stImage"] img { border-radius: 10px; }

/* On narrow windows - or with the sidebar open on a small laptop - stack
   Streamlit columns so text and charts keep a readable width. */
@media (max-width: 1100px) {
  [data-testid="stHorizontalBlock"] { flex-wrap: wrap !important; gap: 0.85rem !important; }
  [data-testid="stHorizontalBlock"] > [data-testid="stColumn"] {
    flex: 1 1 100% !important;
    width: 100% !important;
    min-width: 100% !important;
  }
}

@media (max-width: 900px) {
  .block-container { padding-left: 1rem; padding-right: 1rem; }
  .uh-hero { padding: 24px 20px 22px 20px; border-radius: 13px; }
  .uh-hero h1 { font-size: 1.85rem; }
  .uh-page-head h1 { font-size: 1.5rem; }
}
[data-testid="stMain"] [data-testid="stAlertContainer"],
[data-testid="stAlert"] > div,
[data-testid="stForm"],
[data-testid="stExpander"] details {
  background: transparent;
  border: none;
  box-shadow: none;
  padding-inline: 0;
}
.uh-provenance summary, .uh-footer summary { cursor: pointer; }
</style>
"""


def _esc(value: Any) -> str:
    return html.escape(str(value), quote=True)


def setup_page(title: str = "") -> None:
    """Inject page styling. Page configuration lives only in ``dashboard/app.py``."""
    st.markdown(CSS, unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Headers / sections
# ---------------------------------------------------------------------------
def page_header(title: str, subtitle: str = "") -> None:
    sub = f"<p>{_esc(subtitle)}</p>" if subtitle else ""
    st.markdown(
        f'<div class="uh-page-head"><h1>{_esc(title)}</h1>{sub}</div>',
        unsafe_allow_html=True,
    )


def hero(
    title: str,
    subtitle: str = "",
    chips: list[str] | None = None,
    eyebrow: str = "Urban Heat AI · Read-only dashboard",
) -> None:
    chip_items = "".join(f'<span class="uh-chip">{_esc(chip)}</span>' for chip in (chips or []))
    chips_html = f'<div class="uh-chips">{chip_items}</div>' if chip_items else ""
    st.markdown(
        f'<div class="uh-hero">'
        f'<div class="uh-eyebrow">{_esc(eyebrow)}</div>'
        f"<h1>{_esc(title)}</h1>"
        f"<p>{_esc(subtitle)}</p>"
        f"{chips_html}</div>",
        unsafe_allow_html=True,
    )


def section(title: str, caption: str = "") -> None:
    cap = f"<span>{_esc(caption)}</span>" if caption else ""
    st.markdown(
        f'<div class="uh-section"><h3>{_esc(title)}</h3>{cap}</div>',
        unsafe_allow_html=True,
    )
    st.write("")


def kpis(items: list[dict]) -> None:
    cards = []
    for item in items:
        tone = _esc(item.get("tone", ""))
        note_text = item.get("note", "")
        cards.append(
            f'<div class="uh-kpi {tone}">'
            f'<span class="uh-kpi-label">{_esc(item["label"])}</span>'
            f'<span class="uh-kpi-value">{_esc(item["value"])}</span>'
            f'<span class="uh-kpi-note">{_esc(note_text)}</span></div>'
        )
    st.markdown(f'<div class="uh-kpi-grid">{"".join(cards)}</div>', unsafe_allow_html=True)


def metric_card(label: str, value: str, note: str = "", tone: str = "") -> None:
    """Render a single KPI card (for grids that cannot use one ``kpis`` call)."""
    kpis([{"label": label, "value": value, "note": note, "tone": tone}])


def note(text: str, teal: bool = False) -> None:
    css = "uh-note teal" if teal else "uh-note"
    st.markdown(f'<div class="{css}">{text}</div>', unsafe_allow_html=True)


def caption(text: str) -> None:
    if text:
        st.markdown(f'<div class="uh-caption">{text}</div>', unsafe_allow_html=True)


def footer() -> None:
    st.markdown(
        '<details class="uh-footer"><summary>About this study</summary>'
        'Urban Heat AI · 30 cities · Phase 10.5B foundation · seed 42. '
        'LST is land surface temperature, not air temperature. '
        'Explanations use fixed rules (Ollama disabled).</details>',
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Reusable states / badges / placeholders / chart containers
# ---------------------------------------------------------------------------
def status_badge_html(label: str, tone: str = "neutral") -> str:
    return f'<span class="uh-badge {_esc(tone)}">{_esc(label)}</span>'


def status_badge(label: str, tone: str = "neutral") -> None:
    st.markdown(status_badge_html(label, tone), unsafe_allow_html=True)


def empty_state(title: str, message: str, hint: str = "") -> None:
    hint_html = f"<p>{_esc(hint)}</p>" if hint else ""
    st.markdown(
        f'<div class="uh-state empty"><h4>{_esc(title)}</h4>'
        f"<p>{_esc(message)}</p>{hint_html}</div>",
        unsafe_allow_html=True,
    )


def error_state(title: str, message: str, details: Iterable[str] | None = None) -> None:
    items = [item for item in (details or []) if item]
    list_html = ""
    if items:
        list_html = "<ul>" + "".join(f"<li>{_esc(item)}</li>" for item in items) + "</ul>"
    st.markdown(
        f'<div class="uh-state error"><h4>{_esc(title)}</h4>'
        f"<p>{_esc(message)}</p>{list_html}</div>",
        unsafe_allow_html=True,
    )


def loading_state(message: str = "Loading the saved project exports…") -> None:
    st.markdown(
        f'<div class="uh-state loading"><h4>Loading</h4><p>{_esc(message)}</p></div>',
        unsafe_allow_html=True,
    )


def placeholder_card(
    title: str,
    description: str,
    *,
    phase_label: str = "Planned for a later phase",
    bullets: Iterable[str] | None = None,
    footnotes: Iterable[str] | None = None,
) -> None:
    """Meaningful placeholder for future-phase functionality (no fake content)."""
    bullet_html = ""
    items = [item for item in (bullets or []) if item]
    if items:
        bullet_html = "<ul>" + "".join(f"<li>{_esc(item)}</li>" for item in items) + "</ul>"
    foot = "".join(f"<p>{_esc(item)}</p>" for item in (footnotes or []) if item)
    st.markdown(
        f'<div class="uh-state placeholder">'
        f'<div>{status_badge_html(phase_label, "teal")}</div>'
        f"<h4>{_esc(title)}</h4>"
        f"<p>{_esc(description)}</p>{bullet_html}{foot}</div>",
        unsafe_allow_html=True,
    )


@contextmanager
def chart_container(title: str = "", caption_text: str = "") -> Iterator[None]:
    """Bordered container for one chart, table, or figure."""
    with st.container(border=True):
        if title:
            st.markdown(
                f'<div class="uh-chart-title">{_esc(title)}</div>', unsafe_allow_html=True
            )
        yield
        if caption_text:
            caption(caption_text)


def provenance_block(provenance: Any, *, show_caveats: bool = True) -> None:
    """Render the provenance of a displayed value in compact form.

    Accepts a ``Provenance`` object, its ``to_dict()`` output, or a registry
    key.  The source type is always shown; nothing is fabricated for unknown
    keys (an explicit "unregistered" note is rendered instead).
    """
    if isinstance(provenance, str):
        try:
            from dashboard.services.provenance import get_provenance

            provenance = get_provenance(provenance)
        except Exception:
            st.markdown(
                f'<div class="uh-provenance"><strong>Provenance:</strong> '
                f"unregistered key <code>{_esc(provenance)}</code>.</div>",
                unsafe_allow_html=True,
            )
            return
    if hasattr(provenance, "to_dict"):
        payload = provenance.to_dict()
    elif isinstance(provenance, Mapping):
        payload = dict(provenance)
    else:
        st.markdown(
            '<div class="uh-provenance"><strong>Provenance:</strong> '
            "not available for this value.</div>",
            unsafe_allow_html=True,
        )
        return

    source = str(payload.get("source_type", "unknown")).replace("_", " ")
    label = payload.get("label") or payload.get("key") or "Value"
    description = payload.get("description") or ""
    parts = [f"<strong>Provenance:</strong> {_esc(label)}", f"source: {_esc(source)}"]
    if payload.get("model"):
        parts.append(f"model: {_esc(payload['model'])}")
    if payload.get("artifact"):
        parts.append(f"artifact: <code>{_esc(payload['artifact'])}</code>")
    if payload.get("column"):
        parts.append(f"column: <code>{_esc(payload['column'])}</code>")
    line = " · ".join(parts)
    detail = f"<br>{_esc(description)}" if description else ""
    caveats = ""
    if show_caveats and payload.get("caveats"):
        caveats = "<br>Caveats: " + _esc("; ".join(str(c) for c in payload["caveats"]))
    st.markdown(
        f'<details class="uh-provenance"><summary>Data source</summary>{line}{detail}{caveats}</details>',
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Figures, legends, downloads, links
# ---------------------------------------------------------------------------
def figure(path: Path, caption_text: str = "") -> None:
    if not Path(path).exists():
        empty_state(
            "Figure not available",
            f"The optional static figure {Path(path).name} was not found in outputs.",
        )
        return
    st.image(str(path), caption=caption_text or None, use_container_width=True)


def color_legend(low: str, high: str, stops: list[str]) -> None:
    gradient = ", ".join(stops)
    st.markdown(
        f'<div class="uh-legend"><span>{_esc(low)}</span>'
        f'<div class="uh-gradient" style="background:linear-gradient(90deg,{gradient})"></div>'
        f"<span>{_esc(high)}</span></div>",
        unsafe_allow_html=True,
    )


def chip_legend(items: list[tuple[str, str]]) -> None:
    chips = "".join(
        f'<span class="uh-legend-chip"><span class="uh-swatch" style="background:{_esc(color)}"></span>{_esc(label)}</span>'
        for label, color in items
    )
    st.markdown(f'<div class="uh-legend">{chips}</div>', unsafe_allow_html=True)


def download_bytes(path: Path) -> bytes:
    return Path(path).read_bytes()


def page_link(path: str, label: str, help_text: str = "") -> None:
    try:
        st.page_link(path, label=label, help=help_text or None, use_container_width=True)
    except Exception:
        # st.page_link requires a registered navigation page; fall back to a
        # readable card when a page is rendered outside the router (AppTest).
        st.markdown(f"**{label}**  \n{help_text}")


def page_links(links: list[tuple[str, str, str]]) -> None:
    """Render a row of navigation cards. Each tuple is (page path, label, help)."""
    columns = st.columns(len(links))
    for column, (path, label, help_text) in zip(columns, links):
        with column:
            page_link(path, label, help_text)


__all__ = [
    "CSS",
    "caption",
    "chart_container",
    "chip_legend",
    "color_legend",
    "download_bytes",
    "empty_state",
    "error_state",
    "figure",
    "footer",
    "hero",
    "kpis",
    "loading_state",
    "metric_card",
    "note",
    "page_header",
    "page_link",
    "page_links",
    "placeholder_card",
    "provenance_block",
    "section",
    "setup_page",
    "status_badge",
    "status_badge_html",
]
