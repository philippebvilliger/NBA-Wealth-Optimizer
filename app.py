import urllib.parse

import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go

import retirement_simulation as rs
from mvo_optimizer import optimize_mvo, MAX_GOLD


# =====================================================================
# 0. VISUAL STYLE
# =====================================================================

# Fixed colour per portfolio (identity never depends on selection)
PORTFOLIO_COLORS = {
    "Constrained MVO": "#2a78d6",
    "ERC": "#1baf7a",
    "Equal Weight Benchmark": "#eda100",
    "Recommended": "#8a5cd1",
    "Custom": "#c2407e",
}

# Fixed colour per ETF (same order as the validated categorical palette)
ASSET_ORDER = ["SPY", "EFA", "IEF", "GLD", "LQD", "TIP"]
ASSET_COLORS = {
    "SPY": "#2a78d6",
    "EFA": "#eb6834",
    "IEF": "#1baf7a",
    "GLD": "#eda100",
    "LQD": "#e87ba4",
    "TIP": "#008300",
}
ASSET_INFO = {
    "SPY": ("US equities (S&P 500)", "Equity"),
    "EFA": ("Developed intl. equities", "Equity"),
    "IEF": ("US Treasuries 7–10y", "Bonds"),
    "LQD": ("Investment-grade corporates", "Bonds"),
    "TIP": ("Inflation-linked Treasuries", "Bonds"),
    "GLD": ("Gold", "Gold"),
}

# Asset classes shown in the allocation tab (caps depend on the mode)
ASSET_CLASSES = [
    ("Equity", "🏙️", ["SPY", "EFA"]),
    ("Bonds", "🏛️", ["IEF", "LQD", "TIP"]),
    ("Gold", "🥇", ["GLD"]),
]

# Client mandate used in the optimisation scripts
CLIENT_GAMMA = 0.10
CLIENT_MAX_SINGLE_ETF = 0.40
CLIENT_MAX_EQUITY = 0.65

# Candidate gammas for the recommended portfolio (objective_selection.py)
CANDIDATE_GAMMAS = (0.0, 0.01, 0.05, 0.10, 0.25, 0.50, 1.0)
RELAXED_MAX_SINGLE_ETF = 0.50

# Uncertainty bands (sequential blue)
BAND_OUTER = "rgba(158, 197, 244, 0.45)"
BAND_INNER = "rgba(85, 152, 231, 0.45)"
MEDIAN_LINE = "#1c5cab"

# Status colours (always shown with an icon + label)
GOOD = "#0ca30c"
CRITICAL = "#d03b3b"

NAVY = "#14213d"
ORANGE = "#d9631e"
TEXT_SECONDARY = "#52514e"
GRID = "#ebe9e4"
RUIN_THRESHOLD = 10  # percent

# Charts are frozen: no zoom, pan, toolbar or legend toggling
PLOT_CONFIG = {
    "displayModeBar": False,
    "scrollZoom": False,
    "doubleClick": False,
    "showTips": False,
}


def style_figure(fig, height=420, y_title=None, x_title=None):
    """Shared, recessive and non-zoomable chart styling."""
    fig.update_layout(
        height=height,
        margin=dict(l=10, r=10, t=40, b=10),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Source Sans Pro, Segoe UI, sans-serif",
                  size=13, color="#0b0b0b"),
        hoverlabel=dict(bgcolor="white", font_size=13),
        legend=dict(orientation="h", yanchor="bottom", y=1.02,
                    xanchor="left", x=0, title=None,
                    itemclick=False, itemdoubleclick=False),
        dragmode=False,
    )
    fig.update_xaxes(title=x_title, showgrid=False, zeroline=False,
                     linecolor=GRID, fixedrange=True,
                     tickfont=dict(color=TEXT_SECONDARY))
    fig.update_yaxes(title=y_title, gridcolor=GRID, zeroline=False,
                     fixedrange=True, tickfont=dict(color=TEXT_SECONDARY))
    return fig




def show_chart(fig):
    if any(trace.type == "scatter" for trace in fig.data):
        fig.update_layout(
            margin=dict(l=100, r=30, t=55, b=80),
            font=dict(color="#14213d", size=12),
            legend=dict(font=dict(color="#14213d", size=12))
        )
        fig.update_xaxes(
            automargin=True,
            title_standoff=18,
            tickfont=dict(color="#14213d")
        )
        fig.update_yaxes(
            automargin=True,
            title_standoff=18,
            tickfont=dict(color="#14213d")
        )

    st.plotly_chart(fig, width="stretch", config=PLOT_CONFIG, theme=None)




def money(x):
    """Compact dollar formatting: $1.2M, $750k."""
    if abs(x) >= 1e6:
        return f"${x / 1e6:,.1f}M"
    if abs(x) >= 1e3:
        return f"${x / 1e3:,.0f}k"
    return f"${x:,.0f}"


def html(markup):
    """Render raw HTML (no indentation, so Markdown never sees code)."""
    st.markdown(markup, unsafe_allow_html=True)


def status_badge(ok):
    if ok:
        return '<span class="badge badge-ok">✓ Within 10%</span>'
    return '<span class="badge badge-ko">✕ Above 10%</span>'


def kpi_card(icon, label, value, sub, accent):
    return (
        f'<div class="kpi" style="--accent:{accent}">'
        f'<div class="kpi-top"><span class="kpi-icon">{icon}</span>'
        f'<span class="kpi-label">{label}</span></div>'
        f'<div class="kpi-value">{value}</div>'
        f'<div class="kpi-sub">{sub}</div>'
        f'</div>'
    )


def html_table(header, rows, highlight=None, align=None):
    """Simple styled HTML table. rows = list of lists of HTML strings."""
    align = align or ["left"] + ["right"] * (len(header) - 1)
    head = "".join(
        f'<th style="text-align:{a}">{h}</th>'
        for h, a in zip(header, align)
    )
    body = ""
    for i, row in enumerate(rows):
        cls = ' class="hl"' if highlight is not None and i == highlight else ""
        cells = "".join(
            f'<td style="text-align:{a}">{c}</td>'
            for c, a in zip(row, align)
        )
        body += f"<tr{cls}>{cells}</tr>"
    return (
        f'<div class="tbl-wrap"><table class="tbl">'
        f"<thead><tr>{head}</tr></thead><tbody>{body}</tbody>"
        f"</table></div>"
    )


def dot(color):
    return f'<span class="dot" style="background:{color}"></span>'


# Basketball court drawing (original artwork, drawn in SVG)
COURT_SVG = (
    '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 940 500" '
    'preserveAspectRatio="xMidYMid slice">'
    '<g fill="none" stroke="#ffffff" stroke-width="3" stroke-opacity="0.55">'
    '<rect x="4" y="4" width="932" height="492"/>'
    '<line x1="470" y1="4" x2="470" y2="496"/>'
    '<circle cx="470" cy="250" r="60"/><circle cx="470" cy="250" r="20"/>'
    '<rect x="4" y="170" width="186" height="160"/>'
    '<rect x="750" y="170" width="186" height="160"/>'
    '<circle cx="190" cy="250" r="60"/><circle cx="750" cy="250" r="60"/>'
    '<path d="M4 30 L140 30 A237.5 237.5 0 0 1 140 470 L4 470"/>'
    '<path d="M936 30 L800 30 A237.5 237.5 0 0 0 800 470 L936 470"/>'
    '<circle cx="52" cy="250" r="8"/><circle cx="888" cy="250" r="8"/>'
    '</g></svg>'
)
COURT_URI = "data:image/svg+xml;utf8," + urllib.parse.quote(COURT_SVG)
# Fainter version for the banner, so it never competes with the title
HERO_COURT_URI = "data:image/svg+xml;utf8," + urllib.parse.quote(
    COURT_SVG.replace('stroke-opacity="0.55"', 'stroke-opacity="0.22"')
)

BALL_SVG = (
    '<svg viewBox="0 0 100 100" width="64" height="64" '
    'xmlns="http://www.w3.org/2000/svg">'
    '<circle cx="50" cy="50" r="46" fill="#e8711f" stroke="#1b1b1b" '
    'stroke-width="4"/>'
    '<g fill="none" stroke="#1b1b1b" stroke-width="4">'
    '<line x1="50" y1="4" x2="50" y2="96"/>'
    '<line x1="4" y1="50" x2="96" y2="50"/>'
    '<path d="M20 15 Q42 50 20 85"/><path d="M80 15 Q58 50 80 85"/>'
    '</g></svg>'
)


# =====================================================================
# 1. PAGE CONFIGURATION
# =====================================================================

st.set_page_config(
    page_title="NBA Wealth Optimizer",
    page_icon="🏀",
    layout="wide",
    initial_sidebar_state="expanded",
)

html(f"""<style>
/* Hardwood court background */
[data-testid="stApp"] {{
  background-image:
    linear-gradient(rgba(60, 30, 10, 0.18), rgba(60, 30, 10, 0.18)),
    url("{COURT_URI}"),
    repeating-linear-gradient(90deg,
      #c98a4f 0px, #c98a4f 52px, #b4773f 52px, #b4773f 54px,
      #d49a61 54px, #d49a61 106px, #b4773f 106px, #b4773f 108px,
      #c4844a 108px, #c4844a 160px, #b4773f 160px, #b4773f 162px);
  background-size: cover, cover, auto;
  background-attachment: fixed;
  background-position: center;
}}
[data-testid="stHeader"] {{ background: transparent; }}

/* Main content sits on a white card */
.block-container {{
  background: #fcfcfb;
  border-radius: 20px;
  box-shadow: 0 10px 40px rgba(0, 0, 0, 0.30);
  padding: 1.6rem 2.2rem 2rem 2.2rem !important;
  margin: 2.5rem auto 2.5rem auto;
  width: calc(100% - 5rem);
  max-width: 1280px;
}}

/* Sidebar always visible on the left */
[data-testid="stSidebarCollapseButton"],
[data-testid="stSidebarCollapsedControl"],
[data-testid="stExpandSidebarButton"] {{ display: none !important; }}
[data-testid="stSidebar"] h2 {{ color: #f28c28; }}
[data-testid="stSidebar"] h3 {{
  font-size: 0.8rem; text-transform: uppercase; letter-spacing: 0.08em;
  color: #aab6d3; margin-top: 0.6rem;
}}

/* Hero banner */
.hero {{
  position: relative; overflow: hidden;
  display: flex; align-items: center; gap: 22px;
  padding: 26px 30px; border-radius: 16px; margin-bottom: 22px;
  background:
    url("{HERO_COURT_URI}") right -40px center / 46% auto no-repeat,
    linear-gradient(115deg, {NAVY} 0%, #233a6e 60%, {ORANGE} 135%);
  color: #fff;
}}
.hero h1 {{ color: #fff; margin: 0; padding: 0; font-size: 2.3rem; }}
.hero p {{ color: #dfe5f2; margin: 4px 0 10px 0; font-size: 1.05rem; }}
.pill {{
  display: inline-block; padding: 3px 11px; margin-right: 6px;
  border-radius: 999px; font-size: 0.82rem;
  background: rgba(255,255,255,0.14); color: #fff;
  border: 1px solid rgba(255,255,255,0.25);
}}

/* KPI cards */
.kpi-grid {{
  display: grid; grid-template-columns: repeat(4, 1fr);
  gap: 14px; margin: 6px 0 18px 0;
}}
.kpi-grid.three {{ grid-template-columns: repeat(3, 1fr); }}
.kpi {{
  background: #fff; border: 1px solid #e4e2dc; border-radius: 14px;
  padding: 14px 18px 14px 18px;
  border-top: 5px solid var(--accent);
  box-shadow: 0 2px 8px rgba(20, 33, 61, 0.06);
}}
.kpi-top {{ display: flex; align-items: center; gap: 8px; }}
.kpi-icon {{ font-size: 1.15rem; }}
.kpi-label {{ color: {TEXT_SECONDARY}; font-size: 0.9rem; font-weight: 600; }}
.kpi-value {{ font-size: 2.0rem; font-weight: 700; color: #0b0b0b;
  margin-top: 4px; line-height: 1.2; }}
.kpi-sub {{ color: {TEXT_SECONDARY}; font-size: 0.85rem; margin-top: 4px; }}

/* Status badges */
.badge {{
  display: inline-block; padding: 2px 10px; border-radius: 999px;
  font-size: 0.8rem; font-weight: 700; white-space: nowrap;
}}
.badge-ok {{ background: #e3f5e3; color: #076307; border: 1px solid {GOOD}; }}
.badge-ko {{ background: #fbe5e5; color: #9b1f1f; border: 1px solid {CRITICAL}; }}
.tag {{
  display: inline-block; padding: 1px 8px; margin-left: 6px;
  border-radius: 6px; font-size: 0.72rem; font-weight: 700;
  background: {NAVY}; color: #fff; vertical-align: middle;
}}

/* Tables */
.tbl-wrap {{ overflow-x: auto; border: 1px solid #e4e2dc;
  border-radius: 12px; background: #fff; }}
.tbl {{ width: 100%; border-collapse: collapse; font-size: 0.93rem; }}
.tbl th {{
  background: {NAVY}; color: #fff; font-weight: 600;
  padding: 10px 14px; font-size: 0.85rem; white-space: nowrap;
}}
.tbl td {{ padding: 9px 14px; border-top: 1px solid #efede8; }}
.tbl tbody tr:nth-child(even) td {{ background: #faf9f6; }}
.tbl tr.hl td {{ background: #fff3e8 !important; font-weight: 600; }}
.dot {{ display: inline-block; width: 11px; height: 11px;
  border-radius: 50%; margin-right: 8px; vertical-align: middle; }}
.muted {{ color: {TEXT_SECONDARY}; }}

/* Asset-class cards */
.cls {{ background: #fff; border: 1px solid #e4e2dc; border-radius: 14px;
  padding: 12px 16px; margin-bottom: 10px; }}
.cls-head {{ display: flex; justify-content: space-between;
  align-items: baseline; }}
.cls-name {{ font-weight: 700; font-size: 1.0rem; }}
.cls-val {{ font-weight: 700; font-size: 1.5rem; }}
.cls-sub {{ color: {TEXT_SECONDARY}; font-size: 0.82rem; }}
.bar {{ position: relative; height: 10px; background: #efede8;
  border-radius: 999px; margin: 8px 0 4px 0; }}
.bar-fill {{ position: absolute; left: 0; top: 0; bottom: 0;
  border-radius: 999px; background: {NAVY}; }}
.bar-cap {{ position: absolute; top: -4px; bottom: -4px; width: 2px;
  background: {CRITICAL}; }}

/* Tabs */
.stTabs [data-baseweb="tab-list"] {{ gap: 6px; }}
.stTabs [data-baseweb="tab"] {{
  background: #f4f1ec; border-radius: 10px;
  padding: 10px 20px !important; height: auto;
}}
.stTabs [aria-selected="true"] {{ background: {NAVY}; }}
.stTabs [aria-selected="true"] p {{ color: #fff; }}
.stTabs [data-baseweb="tab-highlight"],
.stTabs [data-baseweb="tab-border"] {{ display: none; }}
.advice {{ border-radius: 14px; padding: 14px 18px; margin: 0 0 18px 0;
  border: 1px solid var(--accent); border-left: 6px solid var(--accent);
  background: var(--bg); }}
.advice-title {{ font-weight: 700; font-size: 1.05rem; margin-bottom: 4px; }}
.advice p {{ margin: 4px 0; }}

/* Make text readable in both red and green advice boxes */
.advice,
.advice .advice-title,
.advice p,
.advice p * {{
    color: #202124 !important;
}}

.section-title {{ font-size: 1.15rem; font-weight: 700; margin: 6px 0 6px 0; }}

/* Improve readability throughout the white dashboard */

/* Section headings, portfolio tables and asset-class cards */
.section-title,
.cls,
.tbl tbody td {{
    color: #14213d !important;
}}


/* Make inactive navigation tabs readable */

/* Make all four navigation tab labels more prominent */
.stTabs [role="tab"],
.stTabs [role="tab"] p,
.stTabs [role="tab"] span {{
    font-size: 1rem !important;
    font-weight: 700 !important;
}}

.stTabs [role="tab"][aria-selected="false"],
.stTabs [role="tab"][aria-selected="false"] * {{
    color: #14213d !important;
    opacity: 1 !important;
}}


/* Explanatory notes, footer, toggles and expanders */
.block-container [data-testid="stCaptionContainer"],
.block-container [data-testid="stCaptionContainer"] p,
.block-container [data-testid="stWidgetLabel"] p,
.block-container [data-testid="stExpander"] summary,
.block-container [data-testid="stExpander"] summary p {{
    color: #52514e !important;
}}

/* Make small explanatory text and footer slightly darker */
.stApp [data-testid="stCaptionContainer"],
.stApp [data-testid="stCaptionContainer"] p,
.stApp [data-testid="stCaptionContainer"] * {{
    color: #606060 !important;
    opacity: 1 !important;
}}

</style>""")


# =====================================================================
# 2. CLIENT INPUTS (fixed sidebar)
# =====================================================================

def parse_amount(text):
    """Read '15,000,000', "15'000'000", '$15M' or '750k' as an integer."""
    cleaned = (str(text).strip().lower()
               .replace("$", "").replace(",", "").replace("'", "")
               .replace("’", "").replace(" ", "").replace(" ", ""))
    multiplier = 1
    if cleaned.endswith("m"):
        multiplier, cleaned = 1_000_000, cleaned[:-1]
    elif cleaned.endswith("k"):
        multiplier, cleaned = 1_000, cleaned[:-1]
    try:
        value = float(cleaned) * multiplier
    except ValueError:
        return None
    return int(round(value)) if value >= 0 else None


def money_input(label, key, default):
    """Dollar input displayed with thousands separators (e.g. 15,000,000)."""
    valid_key = f"{key}_valid"
    if key not in st.session_state:
        st.session_state[key] = f"{default:,}"
        st.session_state[valid_key] = default

    def reformat():
        value = parse_amount(st.session_state[key])
        if value is not None:
            st.session_state[valid_key] = value
            st.session_state[key] = f"{value:,}"

    st.text_input(label, key=key, on_change=reformat,
                  help="You can type 15000000, 15,000,000 or 15M.")

    if parse_amount(st.session_state[key]) is None:
        st.error("Please enter a valid positive amount.")

    return st.session_state[valid_key]


with st.sidebar:
    st.header("🏀 Client profile")

    st.subheader("Personal")
    current_age = st.number_input(
        "Current age", min_value=18, max_value=80, value=34, step=1
    )
    retirement_age = st.number_input(
        "Retirement age",
        min_value=int(current_age),
        max_value=90,
        value=max(37, int(current_age)),
        step=1
    )
    final_age = st.slider(
        "Final planning age",
        min_value=int(retirement_age) + 1,
        max_value=110,
        value=max(95, int(retirement_age) + 1)
    )

    st.subheader("Financial")
    initial_wealth = money_input(
        "Current investable wealth ($)", "initial_wealth", 15_000_000
    )
    annual_contribution = money_input(
        "Annual contribution before retirement ($)",
        "annual_contribution", 1_500_000
    )
    annual_spending = st.select_slider(
        "Annual retirement spending ($)",
        options=list(range(100_000, 2_000_001, 50_000)),
        value=750_000,
        format_func=lambda v: f"${v:,}"
    )

    st.subheader("Strategy")
    mode = st.radio(
        "Portfolio choice",
        ["Recommended", "Custom", "Predefined"],
        captions=[
            "Best MVO portfolio for your profile and spending goal",
            "Choose your own risk preference and limits",
            "Portfolios from the analysis scripts",
        ],
    )

    if mode == "Custom":
        custom_gamma = st.select_slider(
            "Return preference γ (higher = more risk)",
            options=[0.0, 0.01, 0.025, 0.05, 0.075, 0.10, 0.15,
                     0.25, 0.50, 1.0],
            value=CLIENT_GAMMA,
            help="Weight on expected return in the MVO objective "
                 "0.5·w'Σw − γ·w'μ. γ = 0 gives the minimum-variance "
                 "portfolio.",
        )
        custom_max_equity = st.slider(
            "Maximum equity allocation (SPY + EFA)",
            min_value=20, max_value=100,
            value=int(CLIENT_MAX_EQUITY * 100), step=5, format="%d%%",
        ) / 100
        custom_max_single = st.slider(
            "Maximum allocation per ETF",
            min_value=25, max_value=100,
            value=int(CLIENT_MAX_SINGLE_ETF * 100), step=5, format="%d%%",
        ) / 100
        st.caption(
            f"Gold is capped at {MAX_GOLD:.0%}. Weights are optimised on "
            "2006–2022 returns, so high γ values look better on paper "
            "than they may be in the future."
        )
    elif mode == "Predefined":
        portfolio = st.selectbox(
            "Portfolio", list(rs.portfolios.keys())
        )
    else:
        st.caption(
            f"Client mandate: ≤ {CLIENT_MAX_SINGLE_ETF:.0%} per ETF, "
            f"≤ {CLIENT_MAX_EQUITY:.0%} equity, ≤ {MAX_GOLD:.0%} gold. "
            "The app tests several γ values and keeps the portfolio with "
            "the lowest probability of ruin for your inputs."
        )

    n_simulations = st.select_slider(
        "Monte Carlo simulations",
        options=[1000, 2500, 5000, 10000],
        value=10000,
        format_func=lambda v: f"{v:,}"
    )

    st.caption(
        "All amounts in today's US dollars. "
        "Assumes 2.5% annual inflation and 0.5% annual fees."
    )


# =====================================================================
# 3. SIMULATION (unchanged model, cached)
# =====================================================================

# Annualised training-period estimates (same as the optimisation scripts)
ASSETS = list(rs.assets)
MU_ANNUAL = rs.train.mean().to_numpy() * 12
COV_ANNUAL = rs.train.cov().to_numpy() * 12

# Weights are passed as tuples (in rs.assets order) so they can be cached
PREDEFINED = {
    name: tuple(float(x) for x in w.reindex(ASSETS).to_numpy())
    for name, w in rs.portfolios.items()
}


def portfolio_stats(weights):
    w = np.asarray(weights)
    return float(w @ MU_ANNUAL), float(np.sqrt(w @ COV_ANNUAL @ w))


@st.cache_data(show_spinner=False)
def optimize_cached(gamma, max_single_etf, max_equity):
    weights = optimize_mvo(
        MU_ANNUAL, COV_ANNUAL, ASSETS, gamma,
        max_single_etf=max_single_etf, max_equity=max_equity,
    )
    return tuple(float(x) for x in weights)


def simulate(
    weights,
    spending,
    planning_age,
    age_now,
    age_retirement,
    wealth_now,
    contribution,
    simulations,
    store_paths=True
):
    result, paths, ruin_age = rs.simulate_portfolio(
        portfolio_weights=np.asarray(weights),
        annual_spending=spending,
        final_age=planning_age,
        current_age=age_now,
        retirement_age=age_retirement,
        initial_wealth=wealth_now,
        annual_contribution=contribution,
        n_simulations=simulations,
        seed=42,
        store_paths=store_paths
    )

    return result, paths, ruin_age


@st.cache_data(show_spinner=False, max_entries=1)
def run_simulation(weights, **kwargs):
    return simulate(weights, **kwargs)



@st.cache_data(show_spinner=False)
def simulate_summary(weights, **kwargs):
    # Same simulation, but only the summary is kept in the cache
    # (the full wealth paths are large and not needed for the search).
    result, _, _ = simulate(weights, **kwargs, store_paths=False)
    return result


sim_args = dict(
    spending=int(annual_spending),
    planning_age=int(final_age),
    age_now=int(current_age),
    age_retirement=int(retirement_age),
    wealth_now=float(initial_wealth),
    contribution=float(annual_contribution),
    simulations=int(n_simulations),
)
profile_args = {k: v for k, v in sim_args.items() if k != "spending"}

# Spending levels searched for the sustainable spending of a portfolio
SUSTAINABLE_GRID = np.arange(50_000, 3_000_001, 10_000)


@st.cache_data(show_spinner=False)
def find_sustainable_spending(weights, **profile):
    # Same random scenarios for every level, so ruin can only rise with
    # spending: a binary search over the grid is enough.
    def ruin_at(level):
        res = simulate_summary(weights, spending=int(level), **profile)
        return res["Ruin Probability (%)"]

    low, high = 0, len(SUSTAINABLE_GRID) - 1
    if ruin_at(SUSTAINABLE_GRID[low]) > RUIN_THRESHOLD:
        return None
    while low < high:
        mid = (low + high + 1) // 2
        if ruin_at(SUSTAINABLE_GRID[mid]) <= RUIN_THRESHOLD:
            low = mid
        else:
            high = mid - 1
    return float(SUSTAINABLE_GRID[low])


def best_candidate(max_single_etf, max_equity):
    # Retirement-based selection (same idea as objective_selection.py):
    # among MVO portfolios with different gammas, keep the one with the
    # lowest probability of ruin for this client profile and spending.
    # On ties (several gammas give the same portfolio), the lowest gamma.
    best = None
    for gamma in CANDIDATE_GAMMAS:
        weights = optimize_cached(gamma, max_single_etf, max_equity)
        res = simulate_summary(weights, **sim_args)
        ruin_g = res["Ruin Probability (%)"]
        if best is None or ruin_g < best["ruin"] - 1e-9:
            best = dict(gamma=gamma, weights=weights, ruin=ruin_g)
    return best


# Build the active portfolio for the selected mode
try:
    if mode == "Recommended":
        with st.spinner("Finding the best portfolio for your profile..."):
            recommendation = best_candidate(
                CLIENT_MAX_SINGLE_ETF, CLIENT_MAX_EQUITY
            )
            recommendation["sustainable"] = find_sustainable_spending(
                recommendation["weights"], **profile_args
            )
            recommendation["relaxed"] = None
            if recommendation["ruin"] > RUIN_THRESHOLD:
                recommendation["relaxed"] = best_candidate(
                    RELAXED_MAX_SINGLE_ETF, CLIENT_MAX_EQUITY
                )
        portfolio = "Recommended"
        active_weights = recommendation["weights"]
        active_gamma = recommendation["gamma"]
        active_max_single = CLIENT_MAX_SINGLE_ETF
        active_max_equity = CLIENT_MAX_EQUITY
    elif mode == "Custom":
        portfolio = "Custom"
        active_weights = optimize_cached(
            custom_gamma, custom_max_single, custom_max_equity
        )
        active_gamma = custom_gamma
        active_max_single = custom_max_single
        active_max_equity = custom_max_equity
    else:
        active_weights = PREDEFINED[portfolio]
        active_gamma = None
        active_max_single = CLIENT_MAX_SINGLE_ETF
        active_max_equity = CLIENT_MAX_EQUITY
except (ValueError, RuntimeError) as err:
    st.error(f"Could not build the portfolio: {err}")
    st.stop()

active_return, active_vol = portfolio_stats(active_weights)
strategy_label = (
    portfolio if active_gamma is None
    else f"{portfolio} (γ = {active_gamma:g})"
)

# Portfolios shown in the comparison tabs: the active one + predefined
compare_set = dict(PREDEFINED)
if mode != "Predefined":
    compare_set = {portfolio: active_weights, **compare_set}

with st.spinner("Running retirement Monte Carlo simulation..."):
    result, paths, ruin_age = run_simulation(active_weights, **sim_args)

ruin = result["Ruin Probability (%)"]
ages = np.linspace(current_age, final_age, paths.shape[1])
p5, p25, p50, p75, p95 = (
    np.percentile(paths, q, axis=0) / 1e6 for q in (5, 25, 50, 75, 95)
)
retire_idx = int(round((retirement_age - current_age) * 12))


# =====================================================================
# 4. HERO + HEADLINE INDICATORS
# =====================================================================

html(
    f'<div class="hero">{BALL_SVG}<div>'
    f"<h1>NBA Wealth Optimizer</h1>"
    f"<p>Quantitative portfolio &amp; retirement planning for a "
    f"professional basketball player approaching retirement.</p>"
    f'<span class="pill">6 ETFs</span>'
    f'<span class="pill">Data 2006–2026</span>'
    f'<span class="pill">{n_simulations:,} Monte Carlo paths</span>'
    f'<span class="pill">Strategy: {strategy_label}</span>'
    f"</div></div>"
)

ok = ruin <= RUIN_THRESHOLD
html(
    '<div class="kpi-grid">'
    + kpi_card(
        "🎯", "Probability of ruin", f"{ruin:.1f}%",
        status_badge(ok) + f' <span class="muted">limit {RUIN_THRESHOLD}%</span>',
        GOOD if ok else CRITICAL,
    )
    + kpi_card(
        "💰", f"Median real wealth at {final_age}",
        money(result["Median Final Real Wealth ($M)"] * 1e6),
        f"5th–95th pct: {money(result['5th Percentile Real Wealth ($M)'] * 1e6)}"
        f" – {money(result['95th Percentile Real Wealth ($M)'] * 1e6)}",
        NAVY,
    )
    + kpi_card(
        "📈", "Probability of real growth",
        f"{result['Probability Real Growth (%)']:.1f}%",
        f"Ends above today's {money(initial_wealth)} (real terms)",
        NAVY,
    )
    + kpi_card(
        "⏱️", "Planning horizon", f"{final_age - retirement_age} yrs",
        f"Retire at {retirement_age} · {retirement_age - current_age} yrs "
        f"of contributions left",
        ORANGE,
    )
    + "</div>"
)


def weights_text(weights):
    w = pd.Series(weights, index=ASSETS).reindex(ASSET_ORDER)
    return " · ".join(f"{a} {x:.0%}" for a, x in w.items() if x > 0.005)


def advice_box(title, lines, accent, background):
    body = "".join(f"<p>{line}</p>" for line in lines)
    html(
        f'<div class="advice" style="--accent:{accent};--bg:{background}">'
        f'<div class="advice-title">{title}</div>{body}</div>'
    )


if mode == "Recommended":
    rec = recommendation
    sustainable = rec["sustainable"]
    sustainable_txt = (
        f"≈ {money(sustainable)} per year" if sustainable is not None
        else f"below {money(SUSTAINABLE_GRID[0])} per year"
    )
    portfolio_line = (
        f"<b>Recommended portfolio:</b> MVO with γ = {rec['gamma']:g} — "
        f"{weights_text(rec['weights'])} "
        f"(expected return {active_return:.1%}, volatility {active_vol:.1%})."
    )

    if rec["ruin"] <= RUIN_THRESHOLD:
        advice_box(
            "✅ Your spending goal is achievable within the client mandate",
            [
                portfolio_line,
                f"Probability of ruin at {money(annual_spending)} per year: "
                f"<b>{rec['ruin']:.1f}%</b> (limit {RUIN_THRESHOLD}%). "
                f"Maximum sustainable spending: <b>{sustainable_txt}</b>.",
            ],
            GOOD, "#f0faf0",
        )
    else:
        lines = [
            f"No MVO portfolio within the mandate (≤ "
            f"{CLIENT_MAX_SINGLE_ETF:.0%} per ETF, ≤ "
            f"{CLIENT_MAX_EQUITY:.0%} equity) keeps the probability of ruin "
            f"below {RUIN_THRESHOLD}% at {money(annual_spending)} per year.",
            portfolio_line + f" Probability of ruin: <b>{rec['ruin']:.1f}%</b>.",
            f"<b>Recommendation:</b> reduce spending to "
            f"<b>{sustainable_txt}</b> to stay within the "
            f"{RUIN_THRESHOLD}% limit.",
        ]
        relaxed = rec["relaxed"]
        if relaxed is not None:
            verdict = (
                "would meet the goal" if relaxed["ruin"] <= RUIN_THRESHOLD
                else "would still not meet the goal"
            )
            lines.append(
                f"<b>Alternative:</b> allowing up to "
                f"{RELAXED_MAX_SINGLE_ETF:.0%} in a single ETF "
                f"({weights_text(relaxed['weights'])}, γ = "
                f"{relaxed['gamma']:g}) gives a ruin probability of "
                f"{relaxed['ruin']:.1f}% and {verdict}, at the cost of a "
                f"more concentrated portfolio. "
                f"Try it in <i>Custom</i> mode."
            )
        advice_box(
            "⚠️ Your spending goal is not achievable within the client mandate",
            lines, CRITICAL, "#fdf2f2",
        )


# =====================================================================
# 5. TABS
# =====================================================================

tab_sim, tab_alloc, tab_compare, tab_sens = st.tabs([
    "📈 Wealth projection",
    "🧩 Allocation",
    "⚖️ Compare portfolios",
    "💸 Spending sensitivity",
])


# ---------------------------------------------------------------------
# 5a. Wealth projection
# ---------------------------------------------------------------------

with tab_sim:
    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=ages, y=p95, mode="lines", line=dict(width=0),
        hoverinfo="skip", showlegend=False
    ))
    fig.add_trace(go.Scatter(
        x=ages, y=p5, mode="lines", line=dict(width=0),
        fill="tonexty", fillcolor=BAND_OUTER,
        name="5th–95th percentile", hoverinfo="skip"
    ))
    fig.add_trace(go.Scatter(
        x=ages, y=p75, mode="lines", line=dict(width=0),
        hoverinfo="skip", showlegend=False
    ))
    fig.add_trace(go.Scatter(
        x=ages, y=p25, mode="lines", line=dict(width=0),
        fill="tonexty", fillcolor=BAND_INNER,
        name="25th–75th percentile", hoverinfo="skip"
    ))
    fig.add_trace(go.Scatter(
        x=ages, y=p50, mode="lines",
        line=dict(color=MEDIAN_LINE, width=2.5),
        name="Median",
        customdata=np.stack([p5, p25, p75, p95], axis=-1),
        hovertemplate=(
            "<b>Age %{x:.1f}</b><br>"
            "Median: $%{y:,.1f}M<br>"
            "25th–75th: $%{customdata[1]:,.1f}M – "
            "$%{customdata[2]:,.1f}M<br>"
            "5th–95th: $%{customdata[0]:,.1f}M – "
            "$%{customdata[3]:,.1f}M<extra></extra>"
        ),
    ))
    fig.add_vline(
        x=retirement_age,
        line=dict(color=TEXT_SECONDARY, dash="dash", width=1.5),
        annotation_text="🏀 Retirement", annotation_position="top right",
        annotation_font_color=TEXT_SECONDARY,
    )
    style_figure(fig, height=460,
                 y_title="Real wealth ($ millions)", x_title="Age")
    fig.update_layout(hovermode="x")
    fig.update_yaxes(rangemode="tozero")
    show_chart(fig)

    html(
        '<div class="kpi-grid three">'
        + kpi_card("🏁", f"Median wealth at retirement ({retirement_age})",
                   money(p50[retire_idx] * 1e6), "Today's dollars", NAVY)
        + kpi_card("📉", f"Pessimistic case at {final_age} (5th pct)",
                   money(p5[-1] * 1e6), "1 in 20 paths end below this",
                   CRITICAL)
        + kpi_card("🚀", f"Optimistic case at {final_age} (95th pct)",
                   money(p95[-1] * 1e6), "1 in 20 paths end above this",
                   GOOD)
        + "</div>"
    )

    st.caption(
        "Shaded bands show the spread of simulated outcomes in today's "
        "purchasing power. Probability of ruin = share of simulations that "
        "deplete the portfolio before the final age. Not a guarantee of "
        "future performance."
    )


# ---------------------------------------------------------------------
# 5b. Allocation
# ---------------------------------------------------------------------

with tab_alloc:
    w = (pd.Series(active_weights, index=ASSETS)
         .reindex(ASSET_ORDER).fillna(0) * 100)
    held = w[w > 0.005]

    html(
        '<div class="kpi-grid three">'
        + kpi_card("📊", "Expected annual return", f"{active_return:.2%}",
                   "Historical mean, 2006–2022", NAVY)
        + kpi_card("〰️", "Annual volatility", f"{active_vol:.2%}",
                   "Historical covariance, 2006–2022", NAVY)
        + kpi_card(
            "⚙️", "Optimisation settings",
            "—" if active_gamma is None else f"γ = {active_gamma:g}",
            f"≤ {active_max_single:.0%} per ETF · ≤ {active_max_equity:.0%} "
            f"equity · ≤ {MAX_GOLD:.0%} gold"
            if active_gamma is not None
            else "Weights loaded from the analysis scripts",
            ORANGE,
        )
        + "</div>"
    )

    left, right = st.columns([5, 4], gap="large")

    with left:
        html('<div class="section-title">Portfolio weights</div>')
        fig_w = go.Figure(go.Pie(
            labels=held.index,
            values=held.values,
            hole=0.62,
            sort=False,
            direction="clockwise",
            marker=dict(colors=[ASSET_COLORS[a] for a in held.index],
                        line=dict(color="#fcfcfb", width=3)),
            texttemplate="<b>%{label}</b><br>%{value:.1f}%",
            textposition="outside",
            textfont=dict(size=14, color="#0b0b0b"),
            customdata=[ASSET_INFO[a][0] for a in held.index],
            hovertemplate=(
                "<b>%{label}</b> · %{customdata}<br>"
                "Weight: %{value:.2f}%<extra></extra>"
            ),
        ))
        fig_w.update_layout(
            height=420, showlegend=False,
            margin=dict(l=40, r=40, t=30, b=30),
            paper_bgcolor="rgba(0,0,0,0)",
            font=dict(family="Source Sans Pro, Segoe UI, sans-serif"),
            annotations=[dict(
                text=(f"<b>{portfolio}</b><br>"
                      f"<span style='color:{TEXT_SECONDARY}'>"
                      f"{len(held)} ETFs held</span>"),
                x=0.5, y=0.5, showarrow=False, font=dict(size=15),
            )],
        )
        show_chart(fig_w)

    with right:
        html('<div class="section-title">Asset classes</div>')
        cards = ""
        class_caps = {
            "Equity": round(active_max_equity * 100),
            "Bonds": None,
            "Gold": round(MAX_GOLD * 100),
        }
        for name, icon, tickers in ASSET_CLASSES:
            cap = class_caps[name]
            val = w.reindex(tickers).sum()
            detail = " + ".join(tickers)
            if cap is None or cap >= 100:
                cap_txt = (f"No class cap · max {active_max_single:.0%} "
                           "per ETF")
                cap_marker = ""
            else:
                cap_txt = f"Cap {cap}%"
                cap_marker = f'<div class="bar-cap" style="left:{cap}%"></div>'
            cards += (
                f'<div class="cls"><div class="cls-head">'
                f'<span class="cls-name">{icon} {name}</span>'
                f'<span class="cls-val">{val:.1f}%</span></div>'
                f'<div class="bar"><div class="bar-fill" '
                f'style="width:{min(val, 100):.1f}%"></div>{cap_marker}</div>'
                f'<div class="cls-sub">{detail} · {cap_txt}</div></div>'
            )
        html(cards)

    html('<div class="section-title">Holdings</div>')
    rows = []
    for a in ASSET_ORDER:
        desc, cls = ASSET_INFO[a]
        rows.append([
            f"{dot(ASSET_COLORS[a])}<b>{a}</b>",
            desc,
            cls,
            f"{w[a]:.2f}%" if w[a] > 0.005 else '<span class="muted">—</span>',
        ])
    html(html_table(["ETF", "Description", "Asset class", "Weight"], rows,
                    align=["left", "left", "left", "right"]))

    alloc_notes = {
        "Recommended": (
            "Weights are re-optimised on 2006–2022 returns for several γ "
            "values; the one with the lowest probability of ruin for your "
            "inputs is shown. It changes with your age, wealth and spending."
        ),
        "Custom": (
            "Weights are re-optimised on 2006–2022 returns with your γ and "
            "allocation limits."
        ),
        "Predefined": (
            "Weights come from the existing optimisation results (training "
            "period 2006–2022). They do not change with the client inputs."
        ),
    }
    st.caption(alloc_notes[mode])


# ---------------------------------------------------------------------
# 5c. Compare portfolios
# ---------------------------------------------------------------------

with tab_compare:
    comparison = {}
    with st.spinner("Simulating all portfolios..."):
        for name, weights in compare_set.items():
            res, pth, _ = simulate(weights, **sim_args)
            comparison[name] = (res, np.median(pth, axis=0) / 1e6)

    html('<div class="section-title">Median real wealth by strategy</div>')

    fig_c = go.Figure()
    # Draw the selected portfolio last so it stays visible on top
    draw_order = [n for n in compare_set if n != portfolio] + [portfolio]
    for name in draw_order:
        res, median_path = comparison[name]
        selected = name == portfolio
        fig_c.add_trace(go.Scatter(
            x=ages, y=median_path, mode="lines",
            name=name + (" (selected)" if selected else ""),
            line=dict(
                color=PORTFOLIO_COLORS[name],
                width=4 if selected else 2.5,
            ),
            hovertemplate=f"{name}: $%{{y:,.1f}}M<extra></extra>",
            legendrank=list(compare_set).index(name),
        ))
    fig_c.add_vline(
        x=retirement_age,
        line=dict(color=TEXT_SECONDARY, dash="dot", width=1.5),
        annotation_text="🏀 Retirement", annotation_position="top right",
        annotation_font_color=TEXT_SECONDARY,
    )
    style_figure(fig_c, height=430,
                 y_title="Median real wealth ($ millions)", x_title="Age")
    fig_c.update_layout(hovermode="x unified")
    fig_c.update_yaxes(rangemode="tozero")
    show_chart(fig_c)

    html('<div class="section-title">Retirement outcomes</div>')
    rows = []
    highlight = None
    for i, name in enumerate(compare_set):
        res, _ = comparison[name]
        r = res["Ruin Probability (%)"]
        exp_ret, vol = portfolio_stats(compare_set[name])
        if name == portfolio:
            highlight = i
        rows.append([
            f"{dot(PORTFOLIO_COLORS[name])}{name}"
            + ('<span class="tag">SELECTED</span>' if name == portfolio else ""),
            f"{exp_ret:.1%}",
            f"{vol:.1%}",
            f"{r:.1f}%",
            status_badge(r <= RUIN_THRESHOLD),
            money(res["Median Final Real Wealth ($M)"] * 1e6),
            money(res["Mean Final Real Wealth ($M)"] * 1e6),
            money(res["5th Percentile Real Wealth ($M)"] * 1e6),
            money(res["95th Percentile Real Wealth ($M)"] * 1e6),
            f"{res['Probability Real Growth (%)']:.1f}%",
        ])
    html(html_table(
        ["Portfolio", "Exp. return", "Volatility", "Ruin prob.",
         "10% limit", "Median final", "Mean final", "5th pct", "95th pct",
         "Real growth prob."],
        rows, highlight=highlight,
        align=["left", "right", "right", "right", "center", "right",
               "right", "right", "right", "right"],
    ))
    st.caption(
        f"Final wealth at age {final_age}, in today's dollars. "
        "Same client profile and random seed for every strategy."
    )


# ---------------------------------------------------------------------
# 5d. Spending sensitivity
# ---------------------------------------------------------------------

spending_levels = np.arange(250_000, 2_000_001, 125_000)


@st.cache_data(show_spinner=False)
def run_spending_sensitivity(
    weights,
    planning_age,
    age_now,
    age_retirement,
    wealth_now,
    contribution,
    simulations
):
    probabilities = []

    for spending in spending_levels:
        sensitivity_result, _, _ = rs.simulate_portfolio(
            portfolio_weights=np.asarray(weights),
            annual_spending=float(spending),
            final_age=planning_age,
            current_age=age_now,
            retirement_age=age_retirement,
            initial_wealth=wealth_now,
            annual_contribution=contribution,
            n_simulations=simulations,
            seed=42,
            store_paths=False
        )

        probabilities.append(
            sensitivity_result["Ruin Probability (%)"]
        )

    return probabilities


sens_kwargs = dict(
    planning_age=int(final_age),
    age_now=int(current_age),
    age_retirement=int(retirement_age),
    wealth_now=float(initial_wealth),
    contribution=float(annual_contribution),
    simulations=int(n_simulations),
)

with tab_sens:
    with st.spinner("Calculating spending sensitivity..."):
        probs = run_spending_sensitivity(active_weights,
                                         **sens_kwargs)

    # Same search as the recommendation banner ($10,000 steps), so the
    # app always shows a single maximum sustainable spending figure.
    max_spend = find_sustainable_spending(active_weights, **profile_args)
    if max_spend is None:
        flag = "below"
    elif max_spend >= SUSTAINABLE_GRID[-1]:
        flag = "above"
    else:
        flag = "ok"

    if flag == "below":
        max_txt, max_sub = "—", f"Even {money(SUSTAINABLE_GRID[0])} exceeds 10%"
        headroom_txt, headroom_sub, headroom_col = "—", "No safe level tested", CRITICAL
    else:
        prefix = "≥ " if flag == "above" else "≈ "
        max_txt = prefix + money(max_spend)
        max_sub = "Highest spending with ruin ≤ 10% ($10k steps)"
        gap = max_spend - annual_spending
        headroom_txt = ("+" if gap >= 0 else "−") + money(abs(gap))
        headroom_sub = ("Room left before the limit" if gap >= 0
                        else "Cut spending by this much")
        headroom_col = GOOD if gap >= 0 else CRITICAL

    html(
        '<div class="kpi-grid three">'
        + kpi_card("🎯", f"Ruin at your spending ({money(annual_spending)})",
                   f"{ruin:.1f}%", status_badge(ok), GOOD if ok else CRITICAL)
        + kpi_card("🛡️", "Max sustainable spending", max_txt, max_sub, NAVY)
        + kpi_card("↔️", "Headroom vs your spending", headroom_txt,
                   headroom_sub, headroom_col)
        + "</div>"
    )

    show_all = st.toggle("Compare with all portfolios", value=False)

    fig_s = go.Figure()
    fig_s.add_hrect(
        y0=0, y1=RUIN_THRESHOLD, fillcolor=GOOD, opacity=0.08,
        line_width=0, layer="below",
        annotation_text="Safe zone (≤ 10% ruin)",
        annotation_position="bottom right",
        annotation_font=dict(color="#076307", size=12),
    )
    fig_s.add_hline(
        y=RUIN_THRESHOLD,
        line=dict(color=CRITICAL, dash="dash", width=1.5),
    )

    names = list(compare_set) if show_all else [portfolio]
    for name in names:
        pr = probs if name == portfolio else run_spending_sensitivity(
            compare_set[name], **sens_kwargs)
        selected = name == portfolio
        fig_s.add_trace(go.Scatter(
            x=spending_levels / 1e6, y=pr,
            mode="lines+markers",
            name=name,
            line=dict(color=PORTFOLIO_COLORS[name],
                      width=3 if selected else 2),
            marker=dict(size=9 if selected else 7,
                        line=dict(color="white", width=2)),
            hovertemplate=(f"<b>{name}</b><br>"
                           "Spending $%{x:.3f}M / yr<br>"
                           "Ruin probability %{y:.1f}%<extra></extra>"),
        ))

    fig_s.add_vline(
        x=annual_spending / 1e6,
        line=dict(color=NAVY, dash="dot", width=1.5),
        annotation_text="Your spending",
        annotation_position="top left",
        annotation_font_color=NAVY,
    )
    if flag == "ok":
        fig_s.add_trace(go.Scatter(
            x=[max_spend / 1e6], y=[RUIN_THRESHOLD], mode="markers",
            marker=dict(symbol="star", size=16, color=NAVY,
                        line=dict(color="white", width=1.5)),
            name="Max sustainable",
            hovertemplate=(f"Max sustainable ≈ {money(max_spend)}"
                           "<extra></extra>"),
        ))

    style_figure(fig_s, height=440,
                 y_title="Probability of ruin (%)",
                 x_title="Annual retirement spending ($ millions)")
    fig_s.update_yaxes(range=[0, 101])
    fig_s.update_xaxes(tickformat="$.2f", ticksuffix="M", dtick=0.25)
    fig_s.update_layout(showlegend=True)
    show_chart(fig_s)

    with st.expander("Show data table"):
        nearest = int(np.argmin(np.abs(spending_levels - annual_spending)))
        rows = [
            [f"${lvl:,.0f}", f"{p:.1f}%", status_badge(p <= RUIN_THRESHOLD)]
            for lvl, p in zip(spending_levels, probs)
        ]
        html(html_table(["Annual spending", "Ruin probability", "10% limit"],
                        rows, highlight=nearest,
                        align=["left", "right", "center"]))

    st.caption(
        f"The curve is drawn in {money(spending_levels[1] - spending_levels[0])} "
        "steps. The maximum sustainable spending is searched separately in "
        "$10k steps, so it can sit slightly off the drawn curve."
    )


# =====================================================================
# 6. FOOTER
# =====================================================================

st.divider()
st.caption(
    "QARM II — Quantitative Asset and Risk Management | Academic project."
)
