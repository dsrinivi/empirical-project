"""Financial calculations for the sector ETF analytics dashboard.

Conventions (monthly data):
    annual return     = mean(monthly return) * 12
    annual volatility = std(monthly return) * sqrt(12)
    annual covariance = monthly covariance * 12
    risk-free (annual)= mean(monthly T-bill) * 12
    Sharpe ratio      = (annual return - annual risk-free) / annual volatility
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize

PERIODS = 12
ASSETS = ["XLE", "XLF", "XLK", "XLRE", "XLY"]
BENCHMARK = "SPY"
RF = "Risk Free"
SECTORS = {
    "XLE": "Energy",
    "XLF": "Financials",
    "XLK": "Technology",
    "XLRE": "Real Estate",
    "XLY": "Consumer Disc.",
    "SPY": "S&P 500",
}


# ---------------------------------------------------------------- data
def load_returns(source) -> pd.DataFrame:
    """Read the workbook: ticker row is the header row, data below, Date index."""
    raw = pd.read_excel(source, header=None)
    hdr = raw.index[raw.iloc[:, 0].astype(str).str.strip().eq("Date")][0]
    df = raw.iloc[hdr + 1 :].copy()
    df.columns = [str(c).strip() for c in raw.iloc[hdr]]
    df["Date"] = pd.to_datetime(df["Date"])
    df = df.set_index("Date").apply(pd.to_numeric, errors="coerce").dropna(how="all")
    return df[ASSETS + [BENCHMARK, RF]].sort_index()


# ---------------------------------------------------------------- statistics
def annual_rf(df: pd.DataFrame) -> float:
    return float(df[RF].mean() * PERIODS)


def asset_stats(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    r = df[cols]
    rf = annual_rf(df)
    ret = r.mean() * PERIODS
    vol = r.std() * np.sqrt(PERIODS)
    out = pd.DataFrame({"Return": ret, "Volatility": vol, "Sharpe": (ret - rf) / vol})
    out["Max Drawdown"] = [max_drawdown(r[c]) for c in cols]
    out["Total Return"] = (1 + r).prod() - 1
    return out


def covariance(df: pd.DataFrame, cols: list[str], annualized: bool = True) -> pd.DataFrame:
    c = df[cols].cov()
    return c * PERIODS if annualized else c


def correlation(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    return df[cols].corr()


def cumulative(r: pd.DataFrame | pd.Series) -> pd.DataFrame | pd.Series:
    """Growth of $1."""
    return (1 + r).cumprod()


def drawdown(r: pd.Series) -> pd.Series:
    w = cumulative(r)
    return w / w.cummax() - 1


def max_drawdown(r: pd.Series) -> float:
    return float(drawdown(r).min())


# ---------------------------------------------------------------- portfolio math
def port_return(w, mu) -> float:
    return float(np.dot(w, mu))


def port_vol(w, cov) -> float:
    return float(np.sqrt(np.dot(w, np.dot(cov, w))))


def port_sharpe(w, mu, cov, rf) -> float:
    return (port_return(w, mu) - rf) / port_vol(w, cov)


def _setup(n, max_w):
    bounds = [(0.0, max_w)] * n
    cons = [{"type": "eq", "fun": lambda w: np.sum(w) - 1.0}]
    x0 = np.full(n, 1.0 / n)
    return bounds, cons, x0


def max_sharpe(mu, cov, rf, max_w: float = 1.0) -> np.ndarray:
    """Long-only tangency portfolio (weights sum to 1, 0 <= w <= max_w)."""
    mu, cov = np.asarray(mu), np.asarray(cov)
    bounds, cons, x0 = _setup(len(mu), max_w)
    res = minimize(lambda w: -port_sharpe(w, mu, cov, rf), x0, method="SLSQP",
                   bounds=bounds, constraints=cons, options={"ftol": 1e-12, "maxiter": 1000})
    return _clean(res.x)


def min_variance(cov, max_w: float = 1.0) -> np.ndarray:
    cov = np.asarray(cov)
    bounds, cons, x0 = _setup(len(cov), max_w)
    res = minimize(lambda w: w @ cov @ w, x0, method="SLSQP",
                   bounds=bounds, constraints=cons, options={"ftol": 1e-14, "maxiter": 1000})
    return _clean(res.x)


def efficient_frontier(mu, cov, max_w: float = 1.0, points: int = 60):
    """Minimum-variance volatility for a grid of target returns (long-only)."""
    mu, cov = np.asarray(mu), np.asarray(cov)
    w_min = min_variance(cov, max_w)
    lo = port_return(w_min, mu)
    # highest attainable return under the weight cap: fill best assets greedily
    hi, left = 0.0, 1.0
    for i in np.argsort(-mu):
        take = min(max_w, left)
        hi += take * mu[i]
        left -= take
        if left <= 1e-12:
            break
    bounds, _, _ = _setup(len(mu), max_w)
    vols, rets, x0 = [], [], w_min
    for t in np.linspace(lo, hi, points):
        cons = [{"type": "eq", "fun": lambda w: np.sum(w) - 1.0},
                {"type": "eq", "fun": lambda w, t=t: w @ mu - t}]
        res = minimize(lambda w: w @ cov @ w, x0, method="SLSQP", bounds=bounds,
                       constraints=cons, options={"ftol": 1e-14, "maxiter": 1000})
        if res.success:
            x0 = res.x
            rets.append(t)
            vols.append(port_vol(res.x, cov))
    return np.array(vols), np.array(rets)


def random_portfolios(mu, cov, rf, n: int = 4000, seed: int = 7):
    mu, cov = np.asarray(mu), np.asarray(cov)
    w = np.random.default_rng(seed).dirichlet(np.ones(len(mu)) * 0.6, n)
    r = w @ mu
    v = np.sqrt(np.einsum("ij,jk,ik->i", w, cov, w))
    return v, r, (r - rf) / v


def _clean(w: np.ndarray) -> np.ndarray:
    w = np.where(np.abs(w) < 1e-6, 0.0, w)
    w = np.clip(w, 0, None)
    return w / w.sum()


# ---------------------------------------------------------------- benchmark
def portfolio_series(df: pd.DataFrame, weights: pd.Series) -> pd.Series:
    """Monthly returns of a portfolio rebalanced to fixed weights each month."""
    return df[weights.index].mul(weights.values, axis=1).sum(axis=1)


def compare(port: pd.Series, bench: pd.Series, rf_m: pd.Series) -> pd.DataFrame:
    rf = rf_m.mean() * PERIODS
    rows = {}
    for name, r in {"Optimal": port, "SPY": bench}.items():
        ret, vol = r.mean() * PERIODS, r.std() * np.sqrt(PERIODS)
        rows[name] = {
            "Return": ret,
            "Volatility": vol,
            "Sharpe": (ret - rf) / vol,
            "Max Drawdown": max_drawdown(r),
            "Total Return": (1 + r).prod() - 1,
        }
    out = pd.DataFrame(rows).T
    beta = np.cov(port, bench)[0, 1] / bench.var()
    out.loc["Optimal", "Beta"] = beta
    out.loc["SPY", "Beta"] = 1.0
    ex = port - bench
    out.loc["Optimal", "Tracking Error"] = ex.std() * np.sqrt(PERIODS)
    out.loc["Optimal", "Alpha"] = (port.mean() - rf_m.mean() - beta * (bench.mean() - rf_m.mean())) * PERIODS
    return out
