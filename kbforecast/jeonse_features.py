"""Feature sets for the jeonse-specific research (v9 PR C). Production forecasts do not use any of the extras here.

What the feature names mean after `KBPanel.swap_target()` (this is how the jeonse index is forecast): the engine builds its features from
`kb.sale` as "the target" and `kb.jeonse` as "the other index". Swapped, the target is the **jeonse** index and the other index is the **sale** index, so

  * the plain momentum features (`r1`..`r52`, `vol*`, `dd*`, `acc*`) are jeonse-price features;
  * the `jeonse` group (`jr4`, `jr13`, `jr26`, `jr52`, `rc26`, `rc52`, `sj_dev156`, `sj_z156`) is built from the other index, i.e. **sale** returns:
    `jr*` = sale-index returns, `rc26` = sale return - jeonse return (a relative return, *not* a jeonse-over-sale price ratio), and
    `sj_*` = deviation of log(jeonse) - log(sale) from its 156-week mean, the *opposite sign* of the sale model's `sj_*`;
  * the sentiment indicators are the same for both targets, and so are the names `jeonse_supply_*` / `jeonse_txn_*` (jeonse market surveys).

No feature is a jeonse-to-sale price *ratio* in the sense of the real jeonse ratio (전세가율); an index ratio depends on the arbitrary base of two
indices and is never presented as one.

The groups `own`, `own2`, `sentiment`, `sent2`, `sent3` and the relative-strength features are what the production model uses (minus the pruned list);
the `jeonse` group is computed but excluded from every production model.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .engine import PRUNED_FEATURES, model_columns
from .features import FeatureSet

OWN_UNPRUNED = ["r1", "r2", "r4", "r6", "r8", "r13", "r26", "r39", "r52", "acc8", "acc13", "acc26", "vol13", "vol52", "trend_t13", "dd26", "dd52", "up52", "gap26", "r4_over_vol"]
SENTIMENT_RESTORED = ["jeonse_txn_lvl", "jeonse_txn_d4", "jeonse_txn_d8", "jeonse_txn_d13", "jeonse_txn_d26", "jeonse_txn_ma4dev", "jeonse_txn_dev156", "jeonse_supply_z52", "jeonse_txn_z52",
                      "jeonse_supply_vs_prov_d13", "jeonse_txn_vs_prov_d13"]
CROSS_INDEX = ["jr4", "jr13", "jr26", "jr52", "rc26", "rc52", "sj_dev156", "sj_z156"]


def _run_length(change: pd.DataFrame, cap: int = 52) -> pd.DataFrame:
    """Signed number of consecutive weeks in which the 4-week change kept its sign (positive = rising run), capped at `cap`. Uses past values only."""
    sign = np.sign(change.to_numpy(dtype=float))
    out = np.zeros_like(sign)
    for t in range(len(sign)):
        same = (sign[t] == sign[t - 1]) & (sign[t] != 0) if t else np.zeros(sign.shape[1], bool)
        out[t] = np.where(same, out[t - 1] + sign[t], sign[t]) if t else sign[t]
    return pd.DataFrame(np.clip(out, -cap, cap), index=change.index, columns=change.columns)


def extra_features(fs: FeatureSet, hierarchy: pd.DataFrame) -> pd.DataFrame:
    """New jeonse-research columns (`jx_*`), aligned to `fs.X` (all use values up to the row's own date only).

    jx_run_len        signed length of the current rising / falling run of the 4-week jeonse change
    jx_supply_mom_gap jeonse supply index 52-week z-score minus the 13-week jeonse trend t-statistic (survey versus price momentum)
    jx_supply_x_txn13 13-week change of the jeonse supply index times that of the jeonse trading-activity index
    jx_rel4, jx_rel8  4 / 8-week jeonse return minus that of the region's reference aggregate
    jx_vs_seoul_r13   13-week return minus Seoul's;  jx_vs_nat_r13  13-week return minus the nation's
    """
    X = fs.X
    wide = lambda name: X[name].unstack("region")  # noqa: E731
    cols = {}
    r4 = wide("r4")
    cols["jx_run_len"] = _run_length(r4).stack(future_stack=True)
    cols["jx_supply_mom_gap"] = X["jeonse_supply_z52"] - X["trend_t13"] if {"jeonse_supply_z52", "trend_t13"} <= set(X.columns) else np.nan
    cols["jx_supply_x_txn13"] = X["jeonse_supply_d13"] * X["jeonse_txn_d13"] if {"jeonse_supply_d13", "jeonse_txn_d13"} <= set(X.columns) else np.nan
    ref = fs.reference
    for k in (4, 8):
        w = wide(f"r{k}")
        ref_cols = [ref.get(c, None) for c in w.columns]
        base = pd.DataFrame({c: (w[rc] if rc in w.columns else np.nan) for c, rc in zip(w.columns, ref_cols)}, index=w.index)
        cols[f"jx_rel{k}"] = (w - base).stack(future_stack=True)
    w13 = wide("r13")
    for name, key in (("jx_vs_seoul_r13", "서울특별시"), ("jx_vs_nat_r13", "전국")):
        cols[name] = (w13.sub(w13[key], axis=0) if key in w13.columns else w13 * np.nan).stack(future_stack=True)
    out = pd.DataFrame({k: (v.reindex(X.index) if isinstance(v, pd.Series) else pd.Series(v, index=X.index)) for k, v in cols.items()}, index=X.index)
    return out.replace([np.inf, -np.inf], np.nan).astype("float32")


def column_sets(fs: FeatureSet, extra: pd.DataFrame) -> dict[str, list[str]]:
    """Named model column lists (all contain the v8 columns): ablations that add ONE feature family at a time to the production feature list."""
    base = model_columns(fs)
    have = set(fs.X.columns) | set(extra.columns)
    add = lambda names: base + [c for c in names if c in have and c not in base]  # noqa: E731
    return {
        "v8": base,
        "own": add(OWN_UNPRUNED + ["jx_run_len"]),
        "sentiment": add(SENTIMENT_RESTORED + ["jx_supply_mom_gap", "jx_supply_x_txn13"]),
        "cross_index": add(CROSS_INDEX),
        "relative": add(["jx_rel4", "jx_rel8", "jx_vs_seoul_r13", "jx_vs_nat_r13"]),
    }


def join_extra(fs: FeatureSet, extra: pd.DataFrame) -> FeatureSet:
    from dataclasses import replace

    return replace(fs, X=pd.concat([fs.X, extra.reindex(fs.X.index)], axis=1))
