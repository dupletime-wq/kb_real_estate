"""Run from checkout root with PYTHONPATH=. python scripts/research_hold.py workbook.xlsx"""

import sys
import numpy as np
import pandas as pd
from pathlib import Path
from kbforecast.kb_panel import parse_kb_panel

from kbforecast.timing import observed_prices, spaced_alerts, turning_alerts


def baseline(raw):
    p = raw.ffill(limit=1)
    d = p.diff()
    shift = p.diff(13).shift(2)
    out = np.zeros(raw.shape, dtype=np.int8)
    for s in (1, -1):
        mask = (s * d < 0) & (s * d.shift() < 0) & (s * shift > 0) & raw.notna()
        out[mask.values] = s
    return spaced_alerts(out)


def study(k):
    cols = k.hierarchy.query("level in ['gu','city']").index.tolist() + ["서울특별시"]
    raw = observed_prices(k, cols)
    dates = raw.index
    assert (dates.diff().dropna() == pd.Timedelta(weeks=1)).all()
    begin = dates.searchsorted("2015")
    split = dates.searchsorted("2022")
    end = len(raw) - 26
    # Compare only periods with at least 45 observations in each centered window.
    valid = raw.rolling(53, center=True, min_periods=1).count() >= 45
    peaks = {}
    for s in (1, -1):
        q = raw * s
        peaks[s] = (
            q.eq(q.rolling(53, center=True, min_periods=45).max())
            & q.gt(q.shift(-1).iloc[::-1].rolling(26, min_periods=20).max().iloc[::-1])
        ).values
    streams = {"old": baseline(raw), "refresh": turning_alerts(raw).values}
    rows = []
    for key, a in streams.items():
        for s in (1, -1):
            same = pd.DataFrame(a == s)
            # For a matched signal require no reversal during the next 13 weeks.
            stable = (a == s) & ~pd.DataFrame(a == -s).iloc[::-1].rolling(
                13
            ).max().iloc[::-1].shift(-1).eq(1).values

            def ahead(x):
                return x.iloc[::-1].rolling(4).max().iloc[::-1].shift(-1).eq(1).values

            ev = peaks[s]
            matched = pd.DataFrame(ev).shift().rolling(4).max().eq(1).values
            sig = (a == s) & valid.shift().rolling(4).min().eq(1).values
            rev = sig & ~stable
            state = pd.DataFrame(a).replace(0, np.nan).ffill()
            aligned = state.eq(s).rolling(14).min().shift(-17).eq(1).values
            data = [
                ev,
                ev & ahead(same),
                ev & ahead(pd.DataFrame(stable)),
                sig,
                sig & matched,
                rev,
                sig & matched & stable,
                ev & aligned,
            ]
            for i in range(begin, end):
                rows.append([key, s, i] + [int(x[i, :-1].sum()) for x in data])
        print(
            key,
            "서울",
            [
                (str(dates[i].date()), int(a[i, -1]))
                for i in np.flatnonzero(a[:, -1])
                if i >= begin
            ],
        )
    df = pd.DataFrame(
        rows,
        columns="key side week events hits held alerts right reverse durable aligned".split(),
    )
    for lo, hi in [(begin, split), (split, end), (begin, end)]:
        part = df[(df.week >= lo) & (df.week < hi)]
        g = part.groupby("key")[df.columns[3:]].sum()
        print(dates[lo], dates[hi - 1])
        print(
            g.assign(
                recall=g.hits / g.events,
                hold=g.held / g.events,
                precision=g.right / g.alerts,
                flip=g.reverse / g.alerts,
            )
            .round(3)
            .to_string()
        )
        if lo == begin and hi == end:
            print(part.groupby(["key", "side"])[df.columns[3:]].sum())
    return df, streams, raw


def intervals(df, block=52):
    cols = ["events", "hits", "held", "alerts", "right", "reverse", "aligned"]

    def by_week(key):
        return df[df.key == key].groupby("week")[cols].sum().to_numpy()

    b = by_week("old")
    g = np.random.default_rng(17)
    idx = (
        g.integers(len(b), size=(5000, int(np.ceil(len(b) / block)), 1))
        + np.arange(block)
    ).reshape(5000, -1)[:, : len(b)] % len(b)

    def score(a):
        e, h, m, n, r, v, w = a[idx].sum(1).T
        return np.array([h / e, m / e, r / n, v / n, w / e])

    print(
        "95% intervals (pp): recall, hold, precision, flip, aligned",
        block,
        np.percentile(
            (score(by_week("refresh")) - score(b)) * 100, [2.5, 97.5], axis=1
        ).round(2),
    )


if __name__ == "__main__":
    df, _, _ = study(parse_kb_panel(Path(sys.argv[1]).read_bytes()))
    for block in (52, 104):
        intervals(df, block)
