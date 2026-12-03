"""Empirical Project calculations, following the course notes (Topics 2-5).

Estimation (Topic 3):  E(r_i) = r_f + average historical excess return
                       Var / Cov estimated from historical EXCESS returns
Annualization:         premium x12, std dev x sqrt(12), covariance x12
Optimal risky P:       maximize Sharpe = (E(r_P) - r_f) / sigma_P, weights sum to 1
Complete portfolio:    y* = (E(r_P) - r_f) / (A sigma_P^2)          (Topic 2)
CAPM / SIM:            r_i - r_f = alpha_i + beta_i (r_M - r_f) + e_i   (Topics 4-5)
APT (one factor):      E(r_P) = r_f + beta_P (E(r_M) - r_f)  for well-diversified P
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import finance as fin  # data loader and long-only SLSQP solvers

P = 12
ASSETS, MKT, RF = fin.ASSETS, fin.BENCHMARK, fin.RF
NAMES = {"XLE": "Energy", "XLF": "Financials", "XLK": "Technology",
         "XLRE": "Real Estate", "XLY": "Consumer Discretionary", "SPY": "S&P 500 (market)"}

load = fin.load_returns


def rf_annual(df, basis="Sample average"):
    return float(df[RF].iloc[-1] * P) if basis == "Latest T-bill" else float(df[RF].mean() * P)


def excess(df):
    return df[ASSETS + [MKT]].sub(df[RF], axis=0)


# ------------------------------------------------------------------ historical statistics
def historical_stats(df, rf):
    ex = excess(df)
    prem = ex.mean() * P
    sd = ex.std() * np.sqrt(P)
    return pd.DataFrame({
        "Avg monthly excess": ex.mean(),
        "Risk premium": prem,
        "Expected return": rf + prem,
        "Std deviation": sd,
        "Sharpe ratio": prem / sd,
        "Min month": df[ASSETS + [MKT]].min(),
        "Max month": df[ASSETS + [MKT]].max(),
    })


def cov_matrix(df, cols, annual=True):
    c = excess(df)[cols].cov()
    return c * P if annual else c


def corr_matrix(df, cols):
    return excess(df)[cols].corr()


# ------------------------------------------------------------------ portfolio optimization
def port_stats(w, prem, V):
    m = float(w @ prem)
    s = float(np.sqrt(w @ V @ w))
    return m, s, m / s


def optimal_risky(prem, V, short=True):
    """Max-Sharpe weights. Short sales allowed -> closed form w ∝ V^-1 · premium."""
    if short:
        z = np.linalg.solve(V, prem)
        return z / z.sum()
    return fin.max_sharpe(prem, V, 0.0)


def min_variance(V, short=True):
    if short:
        z = np.linalg.solve(V, np.ones(len(V)))
        return z / z.sum()
    return fin.min_variance(V)


def frontier(prem, V, short=True, points=120):
    """Minimum-variance frontier as (sigma, premium) arrays and the MVP premium."""
    if short:
        Vi = np.linalg.inv(V)
        one = np.ones(len(prem))
        a, b, c = one @ Vi @ one, one @ Vi @ prem, prem @ Vi @ prem
        d = a * c - b * b
        m_mvp = b / a
        span = max(abs(prem).max(), abs(m_mvp)) * 1.9
        m = np.linspace(m_mvp - span, m_mvp + span, points)
        s = np.sqrt((a * m ** 2 - 2 * b * m + c) / d)
        return s, m, m_mvp
    s, m = fin.efficient_frontier(prem, V, points=60)
    return s, m, float(m.min())


def complete_portfolio(m_p, s_p, A):
    y = m_p / (A * s_p ** 2)
    m_c, s_c = y * m_p, y * s_p
    return y, m_c, s_c


# ------------------------------------------------------------------ CAPM (single index regression)
def regress(y, x):
    n = len(x)
    xm, ym = x.mean(), y.mean()
    sxx = ((x - xm) ** 2).sum()
    b = ((x - xm) * (y - ym)).sum() / sxx
    a = ym - b * xm
    e = y - a - b * x
    s2 = (e ** 2).sum() / (n - 2)
    se_b = np.sqrt(s2 / sxx)
    se_a = np.sqrt(s2 * (1 / n + xm ** 2 / sxx))
    r2 = 1 - (e ** 2).sum() / ((y - ym) ** 2).sum()
    return dict(alpha=a, beta=b, t_alpha=a / se_a, t_beta=b / se_b, r2=r2, sig_e=np.sqrt(s2), resid=e)


def capm_table(df, rf, cols=ASSETS):
    ex = excess(df)
    mrp = ex[MKT].mean() * P
    rows = {}
    for c in cols:
        r = regress(ex[c], ex[MKT])
        prem = ex[c].mean() * P
        sig_e = r["sig_e"] * np.sqrt(P)
        rows[c] = {
            "Alpha": r["alpha"] * P, "t(alpha)": r["t_alpha"],
            "Beta": r["beta"], "t(beta)": r["t_beta"], "R²": r["r2"],
            "Unique risk": sig_e, "Info ratio": r["alpha"] * P / sig_e,
            "Treynor": prem / r["beta"],
            "Historical E(r)": rf + prem, "CAPM E(r)": rf + r["beta"] * mrp,
            "Systematic var": r["beta"] ** 2 * (ex[MKT].var() * P), "Unique var": sig_e ** 2,
        }
    return pd.DataFrame(rows).T, mrp


def market_stats(df):
    m = excess(df)[MKT]
    mrp, sd = m.mean() * P, m.std() * np.sqrt(P)
    return mrp, sd, mrp / sd


# ------------------------------------------------------------------ APT (one factor: well-diversified market)
def apt_table(df, rf, portfolios: dict[str, pd.Series]):
    ex = excess(df)
    mrp = ex[MKT].mean() * P
    rows = {}
    for name, w in portfolios.items():
        rp = ex[w.index].mul(w.values, axis=1).sum(axis=1)
        r = regress(rp, ex[MKT])
        prem = rp.mean() * P
        rows[name] = {
            "Beta": r["beta"], "Historical premium": prem, "APT premium": r["beta"] * mrp,
            "Alpha": prem - r["beta"] * mrp, "t(alpha)": r["t_alpha"],
            "R²": r["r2"], "Unique risk": r["sig_e"] * np.sqrt(P),
            "Historical E(r)": rf + prem, "APT E(r)": rf + r["beta"] * mrp,
        }
    return pd.DataFrame(rows).T, mrp
