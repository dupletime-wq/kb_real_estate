"""Downturn warning flag: a rule-based signal shown next to the forecast, which it never changes.

Fixed before it was evaluated (and not tuned afterwards). At an origin `t`, for a region whose sale index was actually observed (positive, observed)
at the weeks involved:
  decel      the index rose more than 1% over the last 13 weeks, but its pace over the last 4 weeks is under half the pace of the 9 weeks before
  sentiment  both the buying-pressure index (매수우위) and the sale-activity index (매매거래활발) of the region's sentiment scope are below their value 13 weeks ago
  level 1 "둔화 주의"   decel
  level 2 "전환 경계"   decel and sentiment
  level 3 "하락 진행"   the 13-week return is below -0.5%
  level 0               none of these
Everything uses data up to `t` only. Outcome used to judge it: a negative cumulative log return over the next 26 weeks.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .evaluation import nonoverlapping_positions, sign_flip_test
from .kb_panel import KBPanel

RISE_13W = 0.01
DECEL_RATIO = 0.5
FALL_13W = -0.005
OUTCOME_WEEKS = 26
LEVELS = {0: "해당 없음", 1: "둔화 주의", 2: "전환 경계", 3: "하락 진행"}
RULE = {"rise_13w": RISE_13W, "decel_ratio": DECEL_RATIO, "fall_13w": FALL_13W, "outcome_weeks": OUTCOME_WEEKS}


def _observed_log(kb: KBPanel) -> pd.DataFrame:
    price = kb.sale.where(kb.sale > 0)
    if kb.observed is not None:
        price = price.where(kb.observed["sale"].reindex(index=price.index, columns=price.columns).fillna(False).astype(bool))
    return np.log(price)


def _scope_change(kb: KBPanel, key: str, columns: pd.Index, index: pd.DatetimeIndex) -> pd.DataFrame:
    """13-week change of a sentiment indicator for every region, taken from the region's own sentiment scope (NaN if the scope has no series)."""
    frame = kb.sentiment.get(key)
    out = pd.DataFrame(np.nan, index=index, columns=columns)
    if frame is None:
        return out
    change = (frame - frame.shift(13)).reindex(index)
    scope = kb.hierarchy["sentiment_scope"].reindex(columns)
    for region, name in scope.items():
        if name in change.columns:
            out[region] = change[name].to_numpy()
    return out


def downturn_flags(kb: KBPanel) -> pd.DataFrame:
    """Long frame indexed by (date, region): r13, pace4, pace_prev, decel, sentiment, level, label. Rows without a valid 13-week return are left out."""
    logp = _observed_log(kb)
    r13, r4 = logp - logp.shift(13), logp - logp.shift(4)
    pace4, pace_prev = r4 / 4, (r13 - r4) / 9
    decel = (r13 > RISE_13W) & (pace4 < DECEL_RATIO * pace_prev)
    buyer, txn = _scope_change(kb, "buyer", logp.columns, logp.index), _scope_change(kb, "sale_txn", logp.columns, logp.index)
    sentiment = (buyer < 0) & (txn < 0)
    level = pd.DataFrame(0, index=logp.index, columns=logp.columns)
    level = level.mask(decel, 1).mask(decel & sentiment, 2).mask(r13 < FALL_13W, 3)
    out = pd.DataFrame({"r13": r13.stack(), "pace4": pace4.stack(), "pace_prev": pace_prev.stack(), "decel": decel.stack(), "sentiment": sentiment.stack(), "level": level.stack()})
    out = out.dropna(subset=["r13"])
    out.index.names = ["date", "region"]
    out["level"] = out["level"].astype(int)
    out["label"] = out["level"].map(LEVELS)
    return out


def outcomes(kb: KBPanel, weeks: int = OUTCOME_WEEKS) -> pd.Series:
    """Cumulative log return over the next `weeks` weeks where both ends were actually observed (indexed by (date, region))."""
    logp = _observed_log(kb)
    s = (logp.shift(-weeks) - logp).stack(future_stack=True)  # retain unscored origins on pandas 2.x too
    s.index.names = ["date", "region"]
    return s.rename("y")


def evaluate_flags(kb: KBPanel, flags: pd.DataFrame | None = None, weeks: int = OUTCOME_WEEKS) -> dict:
    """How often a negative 26-week return followed each level, and the primary comparison: among origins whose 13-week return is still positive, level 2
    against the other "still rising" origins. The comparison is made per origin date (the share of flagged regions that fell minus the share of the
    others that fell) and tested on dates at least `weeks` apart (non-overlapping outcome windows), sign-flip test, two-sided."""
    flags = downturn_flags(kb) if flags is None else flags
    y = outcomes(kb, weeks)
    d = flags.join(y, how="inner").dropna(subset=["y"])
    d["fell"] = d["y"] < 0
    table = d.groupby("level").agg(n=("fell", "size"), dates=("fell", lambda x: x.index.get_level_values("date").nunique()), fell_pct=("fell", "mean"), mean_return_pct=("y", "mean"))
    table["fell_pct"] *= 100
    table["mean_return_pct"] *= 100
    rising = d[d["r13"] > RISE_13W]
    flagged, others = rising[rising["level"] == 2], rising[rising["level"] != 2]
    by_date = pd.DataFrame({"flagged": flagged.groupby(level="date")["fell"].mean(), "others": others.groupby(level="date")["fell"].mean(), "n_flagged": flagged.groupby(level="date").size()}).dropna()
    by_date["diff"] = by_date["flagged"] - by_date["others"]
    pos = nonoverlapping_positions(by_date.index, weeks) if len(by_date) else np.array([], dtype=int)
    test = sign_flip_test(by_date["diff"].to_numpy()[pos]) if len(pos) else {"p": float("nan"), "total": 0, "effective": 0, "min_p": float("nan"), "method": "none"}
    sample = by_date.iloc[pos] if len(pos) else by_date
    return {"table": table, "dates_with_both": int(len(by_date)), "test_dates": int(len(pos)), "test": test,
            "flagged_fell_pct": float(sample["flagged"].mean() * 100) if len(sample) else float("nan"), "others_fell_pct": float(sample["others"].mean() * 100) if len(sample) else float("nan"),
            "mean_diff_pp": float(sample["diff"].mean() * 100) if len(sample) else float("nan"), "by_date": by_date, "sample_dates": list(sample.index)}


def current_summary(flags: pd.DataFrame) -> pd.DataFrame:
    """Level of every region at the latest origin."""
    last = flags.index.get_level_values("date").max()
    return flags.xs(last, level="date")


# ----------------------------------------------------------------------------- forward log: flags written when they were raised, scored later
def write_flag_log(flags: pd.DataFrame, kb: KBPanel, log_dir: str | Path) -> tuple[Path | None, str]:
    """Append-only record of the flags at the latest origin (every region). The same origin and data are never rewritten."""
    import hashlib

    last = flags.index.get_level_values("date").max()
    data_id = hashlib.sha256(kb.fingerprint.encode()).hexdigest()[:10]
    path = Path(log_dir) / f"{last.date().isoformat()}_{data_id}.csv"
    if path.exists():
        return None, f"이미 기록됨: {path.name}"
    path.parent.mkdir(parents=True, exist_ok=True)
    frame = flags.xs(last, level="date").reset_index()
    frame.insert(0, "origin", last.date().isoformat())
    tmp = path.with_suffix(".tmp")
    frame.to_csv(tmp, index=False, float_format="%.6f")
    tmp.replace(path)  # complete or absent, never half written
    return path, f"기록 완료: {path.name} ({len(frame)}개 지역, 규칙 {RULE})"


def score_flag_log(log_dir: str | Path, kb: KBPanel, weeks: int = OUTCOME_WEEKS) -> pd.DataFrame:
    """Per level, how often a recorded flag was followed by a negative `weeks`-week return, counting only flags whose outcome is now known."""
    frames = [pd.read_csv(p, parse_dates=["origin"]) for p in sorted(Path(log_dir).glob("*.csv"))] if Path(log_dir).is_dir() else []
    if not frames:
        return pd.DataFrame(columns=["level", "n", "origins", "fell_pct"])
    log = pd.concat(frames, ignore_index=True)
    y = outcomes(kb, weeks)
    log["y"] = [y.get((o, r), np.nan) for o, r in zip(log["origin"], log["region"])]
    done = log.dropna(subset=["y"])
    if done.empty:
        return pd.DataFrame({"level": sorted(log["level"].unique()), "n": 0, "origins": 0, "fell_pct": np.nan})
    return done.groupby("level").agg(n=("y", "size"), origins=("origin", "nunique"), fell_pct=("y", lambda s: float((s < 0).mean() * 100))).reset_index()
