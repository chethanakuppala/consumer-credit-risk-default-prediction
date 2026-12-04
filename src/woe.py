"""Weight of Evidence (WoE) binning and Information Value (IV)."""
import numpy as np
import pandas as pd

MISSING = "MISSING"


class WoEBinner:
    """Quantile-bin numeric features (with a separate missing bin), group
    categoricals by level, and replace each value by its bin's WoE.

    WoE = ln(%good / %bad), so higher WoE = lower risk.
    Bins with <5% of rows are merged with their neighbour to keep WoE stable.
    """

    def __init__(self, n_bins: int = 8, min_bin_share: float = 0.05, eps: float = 0.5):
        self.n_bins = n_bins
        self.min_bin_share = min_bin_share
        self.eps = eps  # Laplace smoothing for empty cells
        self.edges_: dict[str, np.ndarray] = {}
        self.tables_: dict[str, pd.DataFrame] = {}
        self.iv_: dict[str, float] = {}

    # ---------- binning ----------
    def _numeric_edges(self, x: pd.Series) -> np.ndarray:
        xs = x.dropna()
        qs = np.unique(np.nanquantile(xs, np.linspace(0, 1, self.n_bins + 1)))
        if len(qs) < 4:
            # Zero-inflated / low-cardinality (e.g. delinquency counts): quantiles
            # collapse, so cut on the distinct low values instead.
            vals = np.unique(xs[xs <= np.nanquantile(xs, 0.995)])[: self.n_bins]
            qs = np.concatenate(([vals[0]], vals, [np.inf]))
        edges = np.concatenate(([-np.inf], qs[1:-1], [np.inf]))
        # merge thin bins
        while len(edges) > 2:
            counts = pd.cut(x.dropna(), edges, right=True).value_counts(sort=False).to_numpy()
            share = counts / counts.sum()
            i = int(np.argmin(share))
            if share[i] >= self.min_bin_share:
                break
            drop = i if i > 0 else 1  # remove the edge to the left (or right for first bin)
            edges = np.delete(edges, drop if drop < len(edges) - 1 else drop - 1)
        return edges

    def _assign(self, col: str, x: pd.Series) -> pd.Series:
        if col in self.edges_:
            b = pd.cut(x, self.edges_[col], right=True).astype(str)
            return b.where(x.notna(), MISSING)
        return x.astype(str).fillna(MISSING)

    # ---------- fit / transform ----------
    def fit(self, X: pd.DataFrame, y: pd.Series) -> "WoEBinner":
        y = y.to_numpy()
        tot_bad, tot_good = y.sum(), len(y) - y.sum()
        for col in X.columns:
            if pd.api.types.is_numeric_dtype(X[col]) and X[col].nunique() > self.n_bins:
                self.edges_[col] = self._numeric_edges(X[col])
            bins = self._assign(col, X[col])
            t = pd.DataFrame({"bin": bins, "bad": y}).groupby("bin", sort=False)["bad"].agg(["count", "sum"])
            t.columns = ["n", "bad"]
            t["good"] = t["n"] - t["bad"]
            t["bad_rate"] = t["bad"] / t["n"]
            pg = (t["good"] + self.eps) / (tot_good + self.eps * len(t))
            pb = (t["bad"] + self.eps) / (tot_bad + self.eps * len(t))
            t["woe"] = np.log(pg / pb)
            t["iv"] = (pg - pb) * t["woe"]
            self.tables_[col] = t.sort_index()
            self.iv_[col] = float(t["iv"].sum())
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        out = {}
        for col in self.tables_:
            woe_map = self.tables_[col]["woe"]
            bins = self._assign(col, X[col])
            # unseen category -> neutral WoE 0
            out[f"{col}_woe"] = bins.map(woe_map).fillna(0.0).astype(float)
        return pd.DataFrame(out, index=X.index)

    def iv_table(self) -> pd.DataFrame:
        s = pd.Series(self.iv_, name="IV").sort_values(ascending=False)

        def strength(v):
            if v < 0.02:
                return "Not useful"
            if v < 0.1:
                return "Weak"
            if v < 0.3:
                return "Medium"
            if v < 0.5:
                return "Strong"
            return "Very strong"

        return s.to_frame().assign(predictive_power=s.map(strength))
