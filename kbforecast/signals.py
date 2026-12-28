"""Buy / sell signal of a region: two rules chosen on 2009-2018 and scored on 2019-2026 (scripts/research_rules.py). Never an input of the forecast.

A rule is a two-state machine: the region starts as BUY/HOLD, a sell condition moves it to SELL/OUT and it stays there until a buy condition holds.
* model: walk-forward logistic regression of "index higher in 26 weeks" (refit every 26 weeks on labels already closed); sell when p < 0.2, buy when p > 0.8.
* price: sell when the 4-week log change < -1%, buy when it is > +0.5%.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from .kb_panel import KBPanel

MODEL_SELL, MODEL_BUY = 0.2, 0.8
PRICE_WEEKS, PRICE_SELL, PRICE_BUY = 4, 0.01, 0.005
HORIZON, REFIT = 26, 26
TRAIN_FROM, FIRST_SIGNAL = pd.Timestamp("2009-04-06"), pd.Timestamp("2012-01-02")
RULE = f"model<{MODEL_SELL}/>{MODEL_BUY};price{PRICE_WEEKS}w-{PRICE_SELL}/+{PRICE_BUY}"
# Holdout 2019-01-07..2026-12-21, city/gu, 4 weeks between signal and trade, 2% per switch (validation_runs/timing_rule_20261221/results.json)
TRACK = {
    "model": {"annual_pct": 3.63, "max_drawdown_pct": 5.06, "design_annual_pct": 1.62},
    "price_only": {"annual_pct": 3.43, "max_drawdown_pct": 6.60, "design_annual_pct": 2.39},
    "always_hold": {"annual_pct": 2.58, "max_drawdown_pct": 13.22, "design_annual_pct_2012": 1.56, "design_annual_pct_2009": 2.44},
}


def _logistic() -> LogisticRegression:
    """L2 strength C=0.1; scikit-learn 1.10+ spells it alpha=1/C and removes C in 1.14."""
    strength = {"alpha": 10.0} if "alpha" in LogisticRegression().get_params() else {"C": 0.1}
    return LogisticRegression(max_iter=2000, **strength)


def training_regions(kb: KBPanel) -> list[str]:
    level = kb.hierarchy["level"]
    return [c for c in dict.fromkeys(kb.hierarchy.index[level.isin(["city", "gu"])]) if c in kb.sale.columns]


def _log_price(kb: KBPanel, target: str, regions: list[str]) -> pd.DataFrame:
    frame = getattr(kb, target)[regions]
    frame = frame.where(frame > 0)
    if kb.observed is not None:
        frame = frame.where(kb.observed[target][regions].reindex(frame.index).fillna(False).astype(bool))
    return np.log(frame)


def _inputs(kb: KBPanel, regions: list[str]):
    """(observed log price, price carried over gaps of up to 4 weeks, features[week, region, k]) using only data up to each week."""
    logp = _log_price(kb, "sale", regions)
    filled = logp.ffill(limit=4)
    logj = _log_price(kb, "jeonse", regions)
    scope = kb.hierarchy["sentiment_scope"].reindex(regions)

    def sentiment(key):
        frame = kb.sentiment[key].rolling(4, min_periods=3).mean().reindex(logp.index)
        return np.column_stack([frame[s] if s in frame else np.full(len(logp), np.nan) for s in scope])

    buyer, txn = sentiment("buyer"), sentiment("sale_txn")
    back = lambda x: x - np.vstack([np.full((13, x.shape[1]), np.nan), x[:-13]])
    change = [(filled - filled.shift(w)).to_numpy() for w in (4, 13, 26, 52)]
    features = np.stack([*change, buyer, back(buyer), txn, back(txn), (logj - logj.shift(26)).to_numpy()], axis=2)
    return logp, filled, features


def states_from(sell: np.ndarray, buy: np.ndarray, start: np.ndarray | None = None) -> np.ndarray:
    """(weeks, regions) True = BUY/HOLD after the signals of that week. Starts holding; a sell wins a tie."""
    state = np.ones(sell.shape[1:], dtype=bool) if start is None else start
    out = np.empty(sell.shape, dtype=bool)
    for t in range(len(sell)):
        state = np.where(sell[t], False, np.where(buy[t], True, state))
        out[t] = state
    return out


def probabilities(kb: KBPanel, regions: list[str]) -> pd.DataFrame:
    """Walk-forward score that the index is higher 26 weeks later. Trained on city / gu rows only, predicted for `regions`."""
    cities = training_regions(kb)
    logp, _, features = _inputs(kb, cities)
    _, _, scored = _inputs(kb, regions)
    dates = logp.index
    future = (logp.shift(-HORIZON) - logp).to_numpy()
    out = np.full((len(dates), len(regions)), np.nan)
    for block in range(int(dates.searchsorted(FIRST_SIGNAL)), len(dates), REFIT):
        rows = np.arange(int(dates.searchsorted(TRAIN_FROM)), block - HORIZON + 1, 2)  # every label here closed by `block`
        x, y = features[rows].reshape(-1, features.shape[2]), future[rows].reshape(-1)
        keep = np.isfinite(y) & np.isfinite(x[:, :3]).all(axis=1)
        x, target = x[keep], (y[keep] > 0).astype(int)
        if len(np.unique(target)) < 2:
            continue
        median = np.nan_to_num(np.nanmedian(x, axis=0))
        xs = np.where(np.isfinite(x), x, median)
        mu, sd = xs.mean(axis=0), xs.std(axis=0)
        sd[sd == 0] = 1.0
        model = _logistic().fit((xs - mu) / sd, target)
        test = scored[block: block + REFIT]
        z = test.reshape(-1, test.shape[2])
        p = model.predict_proba((np.where(np.isfinite(z), z, median) - mu) / sd)[:, 1]
        out[block: block + REFIT] = np.where(np.isfinite(z[:, :3]).all(axis=1), p, np.nan).reshape(len(test), len(regions))
    return pd.DataFrame(out, index=dates, columns=regions)


def model_states(kb: KBPanel, regions: list[str]) -> pd.DataFrame:
    p = probabilities(kb, regions)
    values = p.to_numpy()
    with np.errstate(invalid="ignore"):
        sell = values < MODEL_SELL
        buy = (values > MODEL_BUY) & ~sell
    return pd.DataFrame(states_from(sell, buy), index=p.index, columns=p.columns)


def price_states(kb: KBPanel, regions: list[str]) -> pd.DataFrame:
    filled = _log_price(kb, "sale", regions).ffill(limit=4)
    change = (filled - filled.shift(PRICE_WEEKS)).to_numpy()
    with np.errstate(invalid="ignore"):
        sell = change < -PRICE_SELL
        buy = (change > PRICE_BUY) & ~sell
    return pd.DataFrame(states_from(sell, buy), index=filled.index, columns=filled.columns)


def current(states: pd.DataFrame) -> pd.DataFrame:
    """Per region: holding or not at the last week, when it last changed and how many weeks ago."""
    values = states.to_numpy()
    rows = []
    for j, region in enumerate(states.columns):
        changed = np.flatnonzero(values[1:, j] != values[:-1, j]) + 1
        since = states.index[changed[-1]] if len(changed) else None
        rows.append({"region": region, "hold": bool(values[-1, j]), "since": since, "weeks": None if since is None else int((states.index[-1] - since).days // 7)})
    return pd.DataFrame(rows).set_index("region")


def signal_table(kb: KBPanel, regions: list[str] | None = None) -> pd.DataFrame:
    """Current state of both rules for every region. `price_known` is False where the latest price was not observed."""
    regions = regions or [c for c in dict.fromkeys(kb.hierarchy.index) if c in kb.sale.columns]
    model, price = current(model_states(kb, regions)), current(price_states(kb, regions))
    out = model.add_prefix("model_").join(price.add_prefix("price_"))
    out["price_known"] = _log_price(kb, "sale", regions).iloc[-1].notna().reindex(out.index).to_numpy()
    return out


def verdict(row: pd.Series) -> str:
    if row["model_hold"] and row["price_hold"]:
        return "매수·보유"
    if not row["model_hold"] and not row["price_hold"]:
        return "매도·관망"
    return "엇갈림"


def write_signal_log(table: pd.DataFrame, kb: KBPanel, log_dir: str | Path) -> tuple[Path | None, str]:
    """Append-only record of the signals at the latest origin. One record per origin: an origin already recorded (from the workbook
    or from the hub) is never written again."""
    import hashlib

    last = kb.sale.index.max()
    path = Path(log_dir) / f"{last.date().isoformat()}_{hashlib.sha256(kb.fingerprint.encode()).hexdigest()[:10]}.csv"
    recorded = sorted(Path(log_dir).glob(f"{last.date().isoformat()}_*.csv"))
    if recorded:
        return None, f"이미 기록됨: {recorded[0].name}"
    path.parent.mkdir(parents=True, exist_ok=True)
    frame = table.reset_index()
    frame.insert(0, "origin", last.date().isoformat())
    frame.insert(1, "rule", RULE)
    tmp = path.with_suffix(".tmp")
    frame.to_csv(tmp, index=False)
    tmp.replace(path)
    return path, f"기록 완료: {path.name} ({len(frame)}개 지역)"


def read_signal_logs(*log_dirs: str | Path) -> pd.DataFrame:
    """Every record of the directories, one row per origin and region (the first directory wins)."""
    paths = [p for d in log_dirs if Path(d).is_dir() for p in sorted(Path(d).glob("*.csv"))]
    if not paths:
        return pd.DataFrame(columns=["origin", "region"])
    log = pd.concat([pd.read_csv(p, parse_dates=["origin"]) for p in paths], ignore_index=True)
    return log.drop_duplicates(["origin", "region"], keep="first")


def score_signal_log(log_dir: str | Path, kb: KBPanel, weeks: int = HORIZON, *more_dirs: str | Path) -> pd.DataFrame:
    """For recorded city / gu signals whose outcome is known: the mean `weeks`-week return and share of falls, by verdict."""
    columns = ["verdict", "n", "origins", "mean_return_pct", "fell_pct"]
    log = read_signal_logs(log_dir, *more_dirs)
    if log.empty:
        return pd.DataFrame(columns=columns)
    cities = training_regions(kb)
    logp = _log_price(kb, "sale", cities)
    ret = (logp.shift(-weeks) - logp).stack().to_dict()
    log["y"] = [ret.get((o, r), np.nan) for o, r in zip(log["origin"], log["region"])]
    done = log.dropna(subset=["y"]).copy()
    if done.empty:
        return pd.DataFrame(columns=columns)
    done["verdict"] = done.apply(verdict, axis=1)
    return done.groupby("verdict").agg(n=("y", "size"), origins=("origin", "nunique"), mean_return_pct=("y", lambda v: float(np.expm1(v).mean() * 100)),
                                       fell_pct=("y", lambda v: float((v < 0).mean() * 100))).reset_index()
