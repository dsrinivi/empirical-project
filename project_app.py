"""Empirical Project dashboard: historical statistics, optimal risky portfolio, CAPM, APT."""
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import project_calcs as pc

st.set_page_config(page_title="Empirical Project", page_icon="📊", layout="wide")
DATA = Path(__file__).parent / "data" / "Group 8 Data.xlsx"

# ------------------------------------------------------------------ style
TEXT, MUTED, BORDER, GRID = "#0F172A", "#475569", "#E2E8F0", "#EEF2F7"
INDIGO, TEAL, CORAL, GREEN = "#4F46E5", "#0EA5A4", "#F43F5E", "#10B981"
COLORS = {"XLE": "#F59E0B", "XLF": "#3B82F6", "XLK": "#14B8A6", "XLRE": "#8B5CF6",
          "XLY": "#EC4899", "SPY": "#334155", "Optimal risky P": INDIGO,
          "Equal-weighted sectors": "#F59E0B", "Minimum variance": TEAL}
FONT = "Inter, 'Segoe UI', system-ui, sans-serif"
CFG = {"displaylogo": False, "modeBarButtonsToRemove": ["lasso2d", "select2d"]}

st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
.stApp, .stApp p, .stApp label, .stMarkdown {{font-family:{FONT};}}
.stApp {{background:#FFFFFF;}}
.block-container {{padding:1.6rem 2.4rem 1.5rem; max-width:1600px;}}
header[data-testid="stHeader"] {{background:transparent;}}
[data-testid="stSidebar"] {{background:#F8FAFC; border-right:1px solid {BORDER};}}
[data-testid="stSidebar"] label p {{font-size:.98rem; font-weight:600; color:{TEXT};}}
div[data-testid="stVerticalBlockBorderWrapper"] {{background:#FFF; border-color:{BORDER}!important;
  border-radius:14px; transition:box-shadow .2s, border-color .2s;}}
div[data-testid="stVerticalBlockBorderWrapper"]:hover {{box-shadow:0 6px 24px rgba(79,70,229,.10);
  border-color:#C7D2FE!important;}}
.brand {{font-weight:700; font-size:1.05rem; color:{TEXT};}} .brand b {{color:{INDIGO};}}
.ptitle {{font-size:1.85rem; font-weight:700; color:{TEXT}; margin:.5rem 0 0;}}
.psub {{font-size:1rem; color:{MUTED}; margin-bottom:.4rem;}}
.kpi {{border:1px solid {BORDER}; border-radius:14px; padding:14px 18px; background:#FFF;
  border-top:4px solid var(--c); transition:transform .15s, box-shadow .15s; height:100%;}}
.kpi:hover {{transform:translateY(-3px); box-shadow:0 8px 22px rgba(15,23,42,.08);}}
.kpi .l {{font-size:.92rem; font-weight:600; color:{MUTED};}}
.kpi .v {{font-size:1.95rem; font-weight:700; color:{TEXT}; font-variant-numeric:tabular-nums;}}
.kpi .s {{font-size:.9rem; color:{MUTED};}}
.ctitle {{font-size:1.12rem; font-weight:700; color:{TEXT}; margin:4px 0 0 4px;}}
.csub {{font-size:.9rem; color:{MUTED}; margin:0 0 4px 4px;}}
.tbl {{width:100%; border-collapse:collapse; font-size:.98rem; color:{TEXT};}}
.tbl th {{text-align:right; font-weight:600; color:{MUTED}; font-size:.86rem; padding:9px 10px;
  border-bottom:2px solid {BORDER}; white-space:nowrap;}}
.tbl th:first-child, .tbl td:first-child {{text-align:left;}}
.tbl td {{text-align:right; padding:9px 10px; border-bottom:1px solid {GRID};
  font-variant-numeric:tabular-nums; white-space:nowrap;}}
.tbl tr:hover td {{background:#F5F7FF;}}
.dot {{display:inline-block; width:10px; height:10px; border-radius:50%; margin-right:8px;}}
.pos {{color:#059669; font-weight:600;}} .neg {{color:{CORAL}; font-weight:600;}}
[data-testid="stButtonGroup"] button p {{font-size:1rem; font-weight:600;}}
#MainMenu, footer {{visibility:hidden;}}
</style>""", unsafe_allow_html=True)


def pct(x, d=1):
    return f"{x * 100:.{d}f}%"


def sign(x, fmt):
    cls = "pos" if x > 0 else "neg" if x < 0 else ""
    return f"<span class='{cls}'>{fmt(x)}</span>"


def style(fig, h=400, legend=True, px=False, py=False):
    fig.update_layout(height=h, margin=dict(l=10, r=14, t=14, b=10), showlegend=legend,
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      font=dict(family=FONT, size=14, color=MUTED),
                      hoverlabel=dict(bgcolor="white", bordercolor=BORDER, font=dict(color=TEXT, size=14)),
                      legend=dict(orientation="h", y=1.02, yanchor="bottom", x=0, font=dict(color=TEXT)))
    ax = dict(gridcolor=GRID, zeroline=False, linecolor=BORDER, tickfont=dict(size=13),
              title_font=dict(size=14, color=TEXT))
    fig.update_xaxes(**ax, tickformat=".0%" if px else None)
    fig.update_yaxes(**ax, tickformat=".0%" if py else None)
    return fig


def head(t, sub=None):
    st.markdown(f"<div class='ctitle'>{t}</div>" + (f"<div class='csub'>{sub}</div>" if sub else ""),
                unsafe_allow_html=True)


def chart(fig, t, sub=None):
    with st.container(border=True):
        head(t, sub)
        st.plotly_chart(fig, use_container_width=True, config=CFG)


def kpis(items):
    accents = [INDIGO, TEAL, "#F59E0B", "#EC4899"]
    for i, (c, (l, v, s)) in enumerate(zip(st.columns(len(items)), items)):
        c.markdown(f"<div class='kpi' style='--c:{accents[i % 4]}'><div class='l'>{l}</div>"
                   f"<div class='v'>{v}</div><div class='s'>{s}</div></div>", unsafe_allow_html=True)
    st.write("")


def table(df, fmts, label="Asset"):
    hdr = "".join(f"<th>{c}</th>" for c in fmts)
    body = ""
    for idx, r in df.iterrows():
        color = COLORS.get(idx, INDIGO)
        cells = "".join(f"<td>{f(r[c])}</td>" for c, f in fmts.items())
        body += f"<tr><td><span class='dot' style='background:{color}'></span><b>{idx}</b></td>{cells}</tr>"
    st.markdown(f"<div style='overflow-x:auto'><table class='tbl'><thead><tr><th>{label}</th>{hdr}"
                f"</tr></thead><tbody>{body}</tbody></table></div>", unsafe_allow_html=True)


def heat(m, scale, zmin, zmax, fmt):
    fig = go.Figure(go.Heatmap(z=m.values, x=m.columns, y=m.index, colorscale=scale, zmin=zmin, zmax=zmax,
                               text=m.values, texttemplate="<b>%{text:" + fmt + "}</b>",
                               textfont=dict(size=15), xgap=3, ygap=3,
                               hovertemplate="%{y} × %{x}: %{z:" + fmt + "}<extra></extra>",
                               colorbar=dict(thickness=10, outlinewidth=0, len=.9)))
    style(fig, 430, legend=False)
    fig.update_xaxes(showgrid=False, tickfont=dict(size=14, color=TEXT))
    fig.update_yaxes(showgrid=False, autorange="reversed", tickfont=dict(size=14, color=TEXT))
    return fig


# ------------------------------------------------------------------ data + controls
data = st.cache_data(pc.load)(str(DATA))
with st.sidebar:
    st.markdown("<div class='brand'><b>●</b> Empirical Project · Group 8</div>", unsafe_allow_html=True)
    st.caption(f"{len(data)} monthly returns · {data.index[0]:%b %Y} – {data.index[-1]:%b %Y}")
    st.divider()
    rf_basis = st.radio("Risk-free rate", ["Sample average", "Latest T-bill"],
                        help="E(r) = r_f + average historical excess return")
    short = st.toggle("Allow short sales", value=True,
                      help="Course notes allow negative weights. Turn off for a long-only portfolio.")
    A = st.slider("Risk aversion A", 1.0, 10.0, 3.0, 0.5, help="Notes: typical investors have 2 < A < 4")
    window = st.radio("Beta regression window", ["All months", "Last 60 months"],
                      help="Notes: betas are typically estimated on the last 60 monthly returns")
    st.divider()
    st.caption("Annualized: premium × 12 · std dev × √12 · covariance × 12. "
               "Variances and covariances use excess returns.")

df = data
rf = pc.rf_annual(df, rf_basis)
ex = pc.excess(df)
prem = (ex[pc.ASSETS].mean() * pc.P).values
V = pc.cov_matrix(df, pc.ASSETS).values
w = pd.Series(pc.optimal_risky(prem, V, short), pc.ASSETS)
m_p, s_p, S_p = pc.port_stats(w.values, prem, V)
w_mv = pc.min_variance(V, short)
y, m_c, s_c = pc.complete_portfolio(m_p, s_p, A)
reg_df = df.tail(60) if window == "Last 60 months" else df

PAGES = ["Historical Statistics", "Optimal Risky Portfolio", "CAPM", "APT"]
page = st.segmented_control("Section", PAGES, default=PAGES[0], key="nav",
                            label_visibility="collapsed") or PAGES[0]
SUBS = {PAGES[0]: "Step 1 · Average excess returns, risk and co-movement of the five sector ETFs",
        PAGES[1]: "Step 2 · Maximum-Sharpe portfolio from the historical covariance matrix",
        PAGES[2]: f"Single-index regressions on SPY · {window.lower()}",
        PAGES[3]: f"One-factor APT with SPY as the well-diversified factor portfolio · {window.lower()}"}
st.markdown(f"<div class='ptitle'>{page}</div><div class='psub'>{SUBS[page]}</div>", unsafe_allow_html=True)

# ================================================================== 1. HISTORICAL STATISTICS
if page == PAGES[0]:
    hs = pc.historical_stats(df, rf)
    sec = hs.loc[pc.ASSETS]
    kpis([("Risk-free rate", pct(rf, 2), f"{rf_basis.lower()} · annual"),
          ("Market risk premium", pct(hs.loc['SPY', 'Risk premium']), "SPY average excess return"),
          ("Highest Sharpe ratio", f"{sec['Sharpe ratio'].max():.2f}", f"{sec['Sharpe ratio'].idxmax()} · SPY {hs.loc['SPY', 'Sharpe ratio']:.2f}"),
          ("Lowest std deviation", pct(sec['Std deviation'].min()), sec['Std deviation'].idxmin())])

    with st.container(border=True):
        head("Historical statistics", "E(r) = r_f + average excess return · std deviation of excess returns")
        table(hs, {"Avg monthly excess": lambda v: pct(v, 2), "Risk premium": pct,
                   "Expected return": pct, "Std deviation": pct,
                   "Sharpe ratio": lambda v: f"{v:.2f}", "Min month": pct, "Max month": pct})

    c1, c2 = st.columns(2)
    with c1:
        with st.container(border=True):
            a, b = st.columns([1.4, 1], vertical_alignment="center")
            with a:
                head("Covariance matrix", "Excess returns · variances on the diagonal")
            scale = b.segmented_control("Scale", ["Annual", "Monthly"], default="Annual",
                                        label_visibility="collapsed", key="cs") or "Annual"
            cv = pc.cov_matrix(df, pc.ASSETS, annual=scale == "Annual")
            st.plotly_chart(heat(cv, [[0, "#EEF2FF"], [.5, "#A5B4FC"], [1, "#4338CA"]],
                                 cv.values.min(), cv.values.max(), ".4f"), use_container_width=True, config=CFG)
    with c2:
        cr = pc.corr_matrix(df, pc.ASSETS)
        chart(heat(cr, [[0, "#F43F5E"], [.5, "#FFFFFF"], [1, "#0EA5A4"]], -1, 1, ".2f"),
              "Correlation matrix", "ρ = Cov(i, j) / (σᵢ σⱼ) · lower ρ = more diversification")

    fig = go.Figure()
    for t in pc.ASSETS + [pc.MKT]:
        r = hs.loc[t]
        fig.add_scatter(x=[r["Std deviation"]], y=[r["Expected return"]], mode="markers+text", name=t,
                        text=[f"<b>{t}</b>"], textposition="top center", textfont=dict(color=TEXT, size=14),
                        marker=dict(size=18, color=COLORS[t], line=dict(color="white", width=2)),
                        hovertemplate=f"<b>{t}</b> · {pc.NAMES[t]}<br>σ %{{x:.1%}} · E(r) %{{y:.1%}}"
                                      f"<br>Sharpe {r['Sharpe ratio']:.2f}<extra></extra>")
    fig.add_scatter(x=[0], y=[rf], mode="markers+text", text=["<b>r<sub>f</sub></b>"], textposition="middle right",
                    marker=dict(size=10, color=TEXT), showlegend=False, hoverinfo="skip")
    style(fig, 380, legend=False, px=True, py=True)
    fig.update_xaxes(title="Standard deviation σ (annual)", range=[0, hs["Std deviation"].max() * 1.15])
    fig.update_yaxes(title="Expected return E(r)", range=[0, hs["Expected return"].max() * 1.2])
    chart(fig, "Mean–standard deviation plot", "Each ETF's historical E(r) against its risk")

# ================================================================== 2. OPTIMAL RISKY PORTFOLIO
elif page == PAGES[1]:
    kpis([("Expected return E(r_P)", pct(rf + m_p), f"risk premium {pct(m_p)}"),
          ("Std deviation σ_P", pct(s_p), "√(wᵀVw), annual"),
          ("Sharpe ratio S_P", f"{S_p:.2f}", "slope of the CAL"),
          ("Short sales", "Allowed" if short else "Not allowed",
           f"{(w < -1e-6).sum()} short position(s)" if short else "all weights ≥ 0")])

    s_f, m_f, m_mvp = pc.frontier(prem, V, short)
    sd = np.sqrt(np.diag(V))
    xmax = max(sd.max(), s_p, s_c) * 1.25
    ymax = max(prem.max(), m_p, m_c) * 1.25 + rf
    c1, c2 = st.columns([1.55, 1])
    with c1:
        fig = go.Figure()
        eff = m_f >= m_mvp - 1e-12
        fig.add_scatter(x=s_f[~eff], y=rf + m_f[~eff], mode="lines", name="Inefficient part",
                        line=dict(color="#93C5FD", width=2.5, dash="dash"), hoverinfo="skip")
        fig.add_scatter(x=s_f[eff], y=rf + m_f[eff], mode="lines", name="Efficient frontier",
                        line=dict(color="#3B82F6", width=3.5),
                        hovertemplate="σ %{x:.1%} · E(r) %{y:.1%}<extra>Frontier</extra>")
        fig.add_scatter(x=[0, xmax], y=[rf, rf + S_p * xmax], mode="lines", name="CAL",
                        line=dict(color=GREEN, width=2.5), hoverinfo="skip")
        for i, t in enumerate(pc.ASSETS):
            fig.add_scatter(x=[sd[i]], y=[rf + prem[i]], mode="markers+text", text=[f"<b>{t}</b>"],
                            textposition="top left" if t == "XLF" else "middle right",
                            textfont=dict(color=TEXT, size=13), showlegend=False,
                            marker=dict(size=12, color=COLORS[t], line=dict(color="white", width=2)),
                            hovertemplate=f"<b>{t}</b><br>σ %{{x:.1%}} · E(r) %{{y:.1%}}<extra></extra>")
        mv_m, mv_s, _ = pc.port_stats(w_mv, prem, V)
        fig.add_scatter(x=[mv_s], y=[rf + mv_m], mode="markers", name="MVP",
                        marker=dict(symbol="diamond", size=14, color="#334155", line=dict(color="white", width=2)),
                        hovertemplate="Minimum variance<br>σ %{x:.1%} · E(r) %{y:.1%}<extra></extra>")
        fig.add_scatter(x=[s_p], y=[rf + m_p], mode="markers", name="Optimal risky P",
                        marker=dict(symbol="star", size=26, color=INDIGO, line=dict(color="white", width=2)),
                        hovertemplate=f"<b>P</b><br>σ %{{x:.1%}} · E(r) %{{y:.1%}}<br>Sharpe {S_p:.2f}<extra></extra>")
        fig.add_scatter(x=[s_c], y=[rf + m_c], mode="markers", name=f"Complete C (A = {A:g})",
                        marker=dict(size=14, color="white", line=dict(color="#EC4899", width=3)),
                        hovertemplate="<b>C</b><br>σ %{x:.1%} · E(r) %{y:.1%}<extra></extra>")
        fig.add_scatter(x=[0], y=[rf], mode="markers", marker=dict(size=9, color=TEXT), showlegend=False,
                        hovertemplate="r<sub>f</sub> %{y:.2%}<extra></extra>")
        style(fig, 500, px=True, py=True)
        fig.update_xaxes(title="Standard deviation σ (annual)", range=[0, xmax])
        fig.update_yaxes(title="Expected return E(r)", range=[0, ymax])
        chart(fig, "Minimum-variance frontier and CAL",
              "P = tangency of the CAL from r_f · dashed = inefficient part below the MVP")
    with c2:
        s = w.sort_values()
        fig = go.Figure(go.Bar(x=s.values, y=s.index, orientation="h",
                               marker=dict(color=[COLORS[t] for t in s.index],
                                           opacity=[.55 if v < 0 else 1 for v in s.values]),
                               text=[pct(v) for v in s.values], textposition="outside",
                               textfont=dict(color=TEXT, size=14), cliponaxis=False,
                               hovertemplate="%{y}: %{x:.1%}<extra></extra>"))
        style(fig, 500, legend=False, px=True)
        lo, hi = min(s.min(), 0), max(s.max(), 0)
        fig.update_xaxes(range=[lo * 1.8 - .1, hi * 1.3 + .05], zeroline=True, zerolinecolor="#94A3B8")
        fig.update_yaxes(tickfont=dict(size=14, color=TEXT))
        chart(fig, "Optimal risky portfolio weights", "Weights sum to 100% · faded bars = short positions")

    c1, c2 = st.columns([1.55, 1])
    with c1:
        with st.container(border=True):
            head("Portfolio P detail", "Risk contribution = wᵢ(Vw)ᵢ / σ_P²")
            rc = w.values * (V @ w.values) / s_p ** 2
            det = pd.DataFrame({"Weight": w.values, "Premium": prem, "Std dev": np.sqrt(np.diag(V)),
                                "Premium contrib.": w.values * prem, "Risk contrib.": rc}, index=pc.ASSETS)
            table(det.sort_values("Weight", ascending=False),
                  {"Weight": lambda v: sign(v, pct), "Premium": pct, "Std dev": pct,
                   "Premium contrib.": lambda v: sign(v, lambda x: pct(x, 2)),
                   "Risk contrib.": lambda v: sign(v, pct)})
            st.caption(f"Check: Σw = {w.sum():.4f} · σ_P² = wᵀVw = {s_p ** 2:.5f}")
    with c2:
        with st.container(border=True):
            head(f"Complete portfolio (A = {A:g})", "y* = (E(r_P) − r_f) / (A σ_P²) · U = E(r) − ½Aσ²")
            U = rf + m_c - 0.5 * A * s_c ** 2
            k1, k2 = st.columns(2)
            k1.metric("y* in risky P", pct(y), "borrowing" if y > 1 else "lending", delta_color="off")
            k2.metric("T-bills 1 − y*", pct(1 - y))
            k1.metric("E(r_C)", pct(rf + m_c))
            k2.metric("σ_C", pct(s_c))
            st.metric("Utility U (certainty equivalent)", pct(U, 2))

# ================================================================== 3. CAPM
elif page == PAGES[2]:
    tab, mrp = pc.capm_table(reg_df, rf)
    mrp_, sm, Sm = pc.market_stats(reg_df)
    kpis([("Market risk premium", pct(mrp), "E(r_M) − r_f, slope of the SML"),
          ("Market std deviation", pct(sm), f"Sharpe of the market {Sm:.2f}"),
          ("Average R²", f"{tab['R²'].mean():.2f}", "share of variance explained by the market"),
          ("Largest |alpha|", pct(tab['Alpha'].abs().max()), f"{tab['Alpha'].abs().idxmax()} · t = {tab.loc[tab['Alpha'].abs().idxmax(), 't(alpha)']:.2f}")])

    with st.container(border=True):
        head("Regression results: rᵢ − r_f = αᵢ + βᵢ (r_M − r_f) + εᵢ",
             "Alpha annualized · |t| > 2 ≈ significant at 5% · Info ratio = α / σ_ε · Treynor = premium / β")
        table(tab, {"Alpha": lambda v: sign(v, lambda x: pct(x, 2)), "t(alpha)": lambda v: f"{v:.2f}",
                    "Beta": lambda v: f"{v:.2f}", "t(beta)": lambda v: f"{v:.1f}", "R²": lambda v: f"{v:.2f}",
                    "Unique risk": pct, "Info ratio": lambda v: sign(v, lambda x: f"{x:.2f}"),
                    "Treynor": lambda v: f"{v:.3f}", "Historical E(r)": pct, "CAPM E(r)": pct})

    c1, c2 = st.columns(2)
    with c1:
        hist_prem = tab["Historical E(r)"] - rf
        bmax = max(tab["Beta"].max(), 1) * 1.2
        fig = go.Figure()
        fig.add_scatter(x=[0, bmax], y=[0, mrp * bmax], mode="lines", name="SML",
                        line=dict(color=INDIGO, width=3), hoverinfo="skip")
        for t in pc.ASSETS:
            b_, p_ = tab.loc[t, "Beta"], hist_prem[t]
            fig.add_scatter(x=[b_, b_], y=[b_ * mrp, p_], mode="lines", showlegend=False,
                            line=dict(color=COLORS[t], width=2, dash="dot"), hoverinfo="skip")
            fig.add_scatter(x=[b_], y=[p_], mode="markers+text", text=[f"<b>{t}</b>"], showlegend=False,
                            textposition={"XLE": "top center", "XLF": "bottom left"}.get(t, "middle right"),
                            textfont=dict(color=TEXT, size=13),
                            marker=dict(size=15, color=COLORS[t], line=dict(color="white", width=2)),
                            hovertemplate=f"<b>{t}</b><br>β %{{x:.2f}} · premium %{{y:.1%}}"
                                          f"<br>α {tab.loc[t, 'Alpha']:.2%}<extra></extra>")
        fig.add_scatter(x=[1], y=[mrp], mode="markers", name="Market (β = 1)",
                        marker=dict(size=13, symbol="square", color=COLORS["SPY"]),
                        hovertemplate="Market<br>premium %{y:.1%}<extra></extra>")
        style(fig, 430, py=True)
        fig.update_xaxes(title="Beta β", range=[0, bmax])
        fig.update_yaxes(title="Average excess return (annual)")
        chart(fig, "Security Market Line", "Above the line = positive alpha · dotted gap = alpha")
    with c2:
        with st.container(border=True):
            a, b = st.columns([2, 1], vertical_alignment="center")
            with a:
                head("Estimating beta", "Monthly excess returns and fitted regression line")
            pick = b.selectbox("Asset", pc.ASSETS, index=2, label_visibility="collapsed")
            exw = pc.excess(reg_df)
            r = pc.regress(exw[pick], exw[pc.MKT])
            xs = np.linspace(exw[pc.MKT].min(), exw[pc.MKT].max(), 2)
            fig = go.Figure()
            fig.add_scatter(x=exw[pc.MKT], y=exw[pick], mode="markers", name="Months",
                            marker=dict(size=8, color=COLORS[pick], opacity=.65, line=dict(color="white", width=1)),
                            customdata=exw.index.strftime("%b %Y"),
                            hovertemplate="%{customdata}<br>Market %{x:.1%} · " + pick + " %{y:.1%}<extra></extra>")
            fig.add_scatter(x=xs, y=r["alpha"] + r["beta"] * xs, mode="lines", name=f"β = {r['beta']:.2f}",
                            line=dict(color=TEXT, width=2.5), hoverinfo="skip")
            style(fig, 382, px=True, py=True)
            fig.update_xaxes(title="Market excess return")
            fig.update_yaxes(title=f"{pick} excess return")
            st.plotly_chart(fig, use_container_width=True, config=CFG)

    c1, c2 = st.columns(2)
    with c1:
        tot = tab["Systematic var"] + tab["Unique var"]
        fig = go.Figure()
        fig.add_bar(y=tab.index, x=tab["Systematic var"] / tot, orientation="h", name="Market (systematic) risk",
                    marker_color=INDIGO, text=[pct(v, 0) for v in tab["Systematic var"] / tot],
                    textposition="inside", insidetextfont=dict(color="white", size=13),
                    hovertemplate="%{y}: %{x:.0%} systematic<extra></extra>")
        fig.add_bar(y=tab.index, x=tab["Unique var"] / tot, orientation="h", name="Unique risk",
                    marker_color="#C7D2FE", text=[pct(v, 0) for v in tab["Unique var"] / tot],
                    textposition="inside", insidetextfont=dict(color=TEXT, size=13),
                    hovertemplate="%{y}: %{x:.0%} unique<extra></extra>")
        style(fig, 330, px=True)
        fig.update_layout(barmode="stack", bargap=.35)
        fig.update_yaxes(tickfont=dict(size=14, color=TEXT))
        chart(fig, "Total risk = systematic + unique", "σᵢ² = βᵢ²σ_M² + σ²_εᵢ · only market risk is priced")
    with c2:
        fig = go.Figure()
        fig.add_bar(x=tab.index, y=tab["Historical E(r)"], name="Historical E(r)", marker_color="#F59E0B",
                    text=[pct(v) for v in tab["Historical E(r)"]], textposition="outside", cliponaxis=False,
                    textfont=dict(color=TEXT, size=12), constraintext="none")
        fig.add_bar(x=tab.index, y=tab["CAPM E(r)"], name="CAPM E(r) = r_f + β·MRP", marker_color=TEAL,
                    text=[pct(v) for v in tab["CAPM E(r)"]], textposition="outside", cliponaxis=False,
                    textfont=dict(color=TEXT, size=12), constraintext="none")
        style(fig, 330, py=True)
        fig.update_layout(barmode="group", bargap=.3)
        fig.update_xaxes(tickfont=dict(size=14, color=TEXT))
        fig.update_yaxes(range=[0, tab[["Historical E(r)", "CAPM E(r)"]].values.max() * 1.25])
        chart(fig, "Historical vs CAPM expected return", "The difference is each ETF's alpha")

# ================================================================== 4. APT
else:
    ports = {"Optimal risky P": w, "Equal-weighted sectors": pd.Series(1 / 5, pc.ASSETS),
             "Minimum variance": pd.Series(w_mv, pc.ASSETS)}
    at, mrp = pc.apt_table(reg_df, rf, ports)
    op = at.loc["Optimal risky P"]
    kpis([("Factor portfolio", "SPY", "well-diversified market proxy"),
          ("Factor risk premium", pct(mrp), "E(r_M) − r_f"),
          ("β of optimal P", f"{op['Beta']:.2f}", f"APT premium {pct(op['APT premium'])}"),
          ("Alpha of optimal P", pct(op['Alpha']), f"t = {op['t(alpha)']:.2f}")])

    with st.container(border=True):
        head("APT pricing of portfolios: E(r_P) = r_f + β_P (E(r_M) − r_f)",
             "APT applies to well-diversified portfolios · high R² / low unique risk = well diversified")
        table(at, {"Beta": lambda v: f"{v:.2f}", "Historical premium": pct, "APT premium": pct,
                   "Alpha": lambda v: sign(v, lambda x: pct(x, 2)), "t(alpha)": lambda v: f"{v:.2f}",
                   "R²": lambda v: f"{v:.2f}", "Unique risk": pct, "Historical E(r)": pct, "APT E(r)": pct},
              label="Portfolio")

    pcol = {"Optimal risky P": INDIGO, "Equal-weighted sectors": "#F59E0B", "Minimum variance": TEAL}
    c1, c2 = st.columns([1.4, 1])
    with c1:
        bmax = max(at["Beta"].max(), 1) * 1.2
        fig = go.Figure()
        fig.add_scatter(x=[0, bmax], y=[0, mrp * bmax], mode="lines", name="APT line",
                        line=dict(color=TEXT, width=2.5), hoverinfo="skip")
        for n, r in at.iterrows():
            fig.add_scatter(x=[r["Beta"], r["Beta"]], y=[r["APT premium"], r["Historical premium"]], mode="lines",
                            showlegend=False, line=dict(color=pcol[n], width=2, dash="dot"), hoverinfo="skip")
            fig.add_scatter(x=[r["Beta"]], y=[r["Historical premium"]], mode="markers", name=n,
                            marker=dict(size=18, color=pcol[n], line=dict(color="white", width=2)),
                            hovertemplate=f"<b>{n}</b><br>β %{{x:.2f}} · premium %{{y:.1%}}"
                                          f"<br>α {r['Alpha']:.2%}<extra></extra>")
        fig.add_scatter(x=[1], y=[mrp], mode="markers", name="SPY (factor)",
                        marker=dict(size=13, symbol="square", color=COLORS["SPY"]),
                        hovertemplate="SPY<br>premium %{y:.1%}<extra></extra>")
        style(fig, 430, py=True)
        fig.update_xaxes(title="Factor beta β_P", range=[0, bmax])
        fig.update_yaxes(title="Average excess return (annual)",
                         range=[min(0, at["Historical premium"].min()) * 1.2, max(at["Historical premium"].max(), mrp * bmax) * 1.15])
        chart(fig, "APT line for well-diversified portfolios", "Dotted gap = alpha relative to the factor model")
    with c2:
        fig = go.Figure(go.Bar(x=at.index, y=at["R²"], marker_color=[pcol[n] for n in at.index],
                               text=[f"{v:.2f}" for v in at["R²"]], textposition="outside", cliponaxis=False,
                               textfont=dict(color=TEXT, size=14), width=.5,
                               customdata=at["Unique risk"],
                               hovertemplate="%{x}<br>R² %{y:.2f} · unique risk %{customdata:.1%}<extra></extra>"))
        style(fig, 430, legend=False)
        fig.update_yaxes(range=[0, 1.1], title="R² on the factor")
        fig.update_xaxes(tickfont=dict(size=13, color=TEXT))
        chart(fig, "How well diversified?", "R² near 1 = unique risk diversified away, as APT assumes")
    st.caption("A multi-factor APT (e.g. Fama-French) adds one factor portfolio per risk factor: "
               "E(r_P) = r_f + Σ β_P,k (E(r_Mk) − r_f). This dataset provides one factor portfolio (SPY).")
