"""
End-to-end credit risk pipeline:
  1. Load data, feature engineering
  2. WoE/IV feature screening + correlation pruning
  3. Logistic regression scorecard (WoE inputs) -> points-based score
  4. Gradient boosting challenger model
  5. Validation: AUC, Gini, KS, Brier, calibration, PSI, gains table
  6. Business layer: expected loss (PD x LGD x EAD) and cut-off strategy
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split

from woe import WoEBinner

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "figures"
RES = ROOT / "results"
FIG.mkdir(exist_ok=True)
RES.mkdir(exist_ok=True)

SEED = 42
TARGET = "default_12m"
LGD = 0.45            # unsecured consumer loss-given-default assumption (Basel F-IRB senior unsecured)
PDO, BASE_SCORE, BASE_ODDS = 20, 600, 50  # 600 points = 50:1 good:bad odds, +20 pts doubles odds
IV_MIN, CORR_MAX = 0.02, 0.70


# ------------------------------------------------------------------ helpers
def ks_stat(y, p):
    fpr, tpr, _ = roc_curve(y, p)
    return float(np.max(tpr - fpr))


def metrics(y, p):
    auc = roc_auc_score(y, p)
    return {
        "AUC": round(auc, 4),
        "Gini": round(2 * auc - 1, 4),
        "KS": round(ks_stat(y, p), 4),
        "Brier": round(brier_score_loss(y, p), 4),
        "LogLoss": round(log_loss(y, p), 4),
    }


def psi(expected, actual, bins=10):
    edges = np.unique(np.quantile(expected, np.linspace(0, 1, bins + 1)))
    edges[0], edges[-1] = -np.inf, np.inf
    e = np.histogram(expected, edges)[0] / len(expected)
    a = np.histogram(actual, edges)[0] / len(actual)
    e, a = np.clip(e, 1e-6, None), np.clip(a, 1e-6, None)
    return float(np.sum((a - e) * np.log(a / e)))


def gains_table(y, p, n=10):
    df = pd.DataFrame({"y": np.asarray(y), "p": p})
    df["decile"] = pd.qcut(df["p"].rank(method="first", ascending=False), n, labels=range(1, n + 1))
    g = df.groupby("decile", observed=True).agg(n=("y", "size"), bads=("y", "sum"), avg_pd=("p", "mean"))
    g["bad_rate"] = g["bads"] / g["n"]
    g["cum_bad_capture"] = g["bads"].cumsum() / g["bads"].sum()
    g["lift"] = g["bad_rate"] / df["y"].mean()
    return g.round(4)


def engineer(df):
    df = df.copy()
    r = 0.12 / 12  # assumed APR for payment estimate
    df["est_monthly_payment"] = df["loan_amount"] * r / (1 - (1 + r) ** -df["term_months"])
    df["payment_to_income"] = df["est_monthly_payment"] / (df["annual_income"] / 12)
    df["loan_to_income"] = df["loan_amount"] / df["annual_income"]
    df["total_late"] = df[["times_30_59_late", "times_60_89_late", "times_90_late"]].sum(axis=1)
    df["ever_90dpd"] = (df["times_90_late"] > 0).astype(int)
    df["income_missing"] = df["annual_income"].isna().astype(int)
    return df


# ------------------------------------------------------------------ pipeline
def main():
    raw = pd.read_csv(ROOT / "data" / "credit_data.csv")
    df = engineer(raw)
    features = [c for c in df.columns if c not in ("customer_id", TARGET)]
    cat_cols = ["home_ownership", "loan_purpose"]

    X_tr, X_te, y_tr, y_te = train_test_split(
        df[features], df[TARGET], test_size=0.3, stratify=df[TARGET], random_state=SEED
    )
    print(f"Train {len(X_tr):,} | Test {len(X_te):,} | bad rate {df[TARGET].mean():.2%}")

    # ---- 1. WoE / IV screening
    binner = WoEBinner(n_bins=8).fit(X_tr, y_tr)
    iv = binner.iv_table()
    iv.to_csv(RES / "information_value.csv")
    print("\nInformation Value:\n", iv)

    candidates = iv[iv["IV"] >= IV_MIN].index.tolist()
    W_tr_all = binner.transform(X_tr)
    corr = W_tr_all[[f"{c}_woe" for c in candidates]].corr().abs()
    selected = []
    for c in candidates:  # already sorted by IV desc -> keep higher-IV of correlated pairs
        if all(corr.loc[f"{c}_woe", f"{s}_woe"] < CORR_MAX for s in selected):
            selected.append(c)
    dropped_corr = [c for c in candidates if c not in selected]
    print(f"\nSelected {len(selected)} features: {selected}")
    print(f"Dropped for correlation > {CORR_MAX}: {dropped_corr}")

    # ---- 2. Logistic regression scorecard
    # WoE up = safer, so every coefficient must be negative. Iteratively drop any
    # feature whose sign flips (a multicollinearity symptom) and refit.
    W_te_all = binner.transform(X_te)
    wrong_sign = []
    while True:
        wcols = [f"{c}_woe" for c in selected]
        W_tr, W_te = W_tr_all[wcols], W_te_all[wcols]
        lr = LogisticRegression(C=1.0, max_iter=2000).fit(W_tr, y_tr)
        coefs = pd.Series(lr.coef_[0], index=selected)
        if (coefs <= 0).all():
            break
        bad = coefs.idxmax()
        wrong_sign.append(bad)
        selected.remove(bad)
    print(f"Dropped for wrong coefficient sign: {wrong_sign}")
    print(f"Final scorecard features ({len(selected)}): {selected}")

    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
    lr_cv = cross_val_score(LogisticRegression(C=1.0, max_iter=2000), W_tr, y_tr, cv=cv, scoring="roc_auc")
    p_lr_tr, p_lr_te = lr.predict_proba(W_tr)[:, 1], lr.predict_proba(W_te)[:, 1]

    # Scorecard points: score = offset + factor * ln(good/bad odds)
    factor = PDO / np.log(2)
    offset = BASE_SCORE - factor * np.log(BASE_ODDS)
    k = len(selected)
    rows = []
    for c in selected:
        t = binner.tables_[c]
        for b, r in t.iterrows():
            pts = -(coefs[c] * r["woe"] + lr.intercept_[0] / k) * factor + offset / k
            rows.append({"feature": c, "bin": b, "n": int(r["n"]), "bad_rate": round(r["bad_rate"], 4),
                         "woe": round(r["woe"], 4), "points": int(round(pts))})
    scorecard = pd.DataFrame(rows)
    scorecard.to_csv(RES / "scorecard.csv", index=False)

    def to_score(p):
        return offset + factor * np.log((1 - p) / p)

    s_tr, s_te = to_score(p_lr_tr), to_score(p_lr_te)

    # ---- 3. Gradient boosting challenger
    Xg_tr, Xg_te = X_tr.copy(), X_te.copy()
    for c in cat_cols:
        Xg_tr[c] = Xg_tr[c].astype("category")
        Xg_te[c] = pd.Categorical(Xg_te[c], categories=Xg_tr[c].cat.categories)
    gbm = HistGradientBoostingClassifier(
        learning_rate=0.05, max_iter=600, max_leaf_nodes=24, min_samples_leaf=80,
        l2_regularization=1.0, early_stopping=True, validation_fraction=0.15,
        n_iter_no_change=40, categorical_features="from_dtype", random_state=SEED,
    )
    gbm_cv = cross_val_score(gbm, Xg_tr, y_tr, cv=cv, scoring="roc_auc")
    gbm.fit(Xg_tr, y_tr)
    p_gb_tr, p_gb_te = gbm.predict_proba(Xg_tr)[:, 1], gbm.predict_proba(Xg_te)[:, 1]

    # ---- 4. Validation
    results = {
        "data": {"rows": len(df), "features_raw": len(raw.columns) - 2, "features_engineered": len(features),
                 "default_rate": round(float(df[TARGET].mean()), 4)},
        "selected_features": selected,
        "dropped_for_correlation": dropped_corr,
        "dropped_for_wrong_sign": wrong_sign,
        "scorecard_coefficients": coefs.round(4).to_dict(),
        "logistic_scorecard": {"train": metrics(y_tr, p_lr_tr), "test": metrics(y_te, p_lr_te),
                               "cv_auc_mean": round(lr_cv.mean(), 4), "cv_auc_std": round(lr_cv.std(), 4)},
        "gradient_boosting": {"train": metrics(y_tr, p_gb_tr), "test": metrics(y_te, p_gb_te),
                              "cv_auc_mean": round(gbm_cv.mean(), 4), "cv_auc_std": round(gbm_cv.std(), 4),
                              "n_trees": int(gbm.n_iter_)},
        "psi_score_train_vs_test": round(psi(s_tr, s_te), 4),
    }

    gains = gains_table(y_te, p_lr_te)
    gains.to_csv(RES / "gains_table_scorecard.csv")
    results["top_decile_bad_capture"] = float(gains["cum_bad_capture"].iloc[0])
    results["top_3_deciles_bad_capture"] = float(gains["cum_bad_capture"].iloc[2])
    results["top_decile_lift"] = float(gains["lift"].iloc[0])

    # ---- 5. Expected loss and cut-off strategy (test portfolio, scorecard PD)
    ead = X_te["loan_amount"].to_numpy()
    el = p_lr_te * LGD * ead
    yv = y_te.to_numpy()
    actual_loss = yv * LGD * ead
    results["expected_loss"] = {
        "LGD_assumption": LGD,
        "portfolio_EAD": round(float(ead.sum()), 0),
        "predicted_EL": round(float(el.sum()), 0),
        "realized_loss_proxy": round(float(actual_loss.sum()), 0),
        "EL_rate_pct_of_EAD": round(float(el.sum() / ead.sum() * 100), 2),
    }
    cut = []
    for c in range(480, 700, 10):
        a = s_te >= c
        cut.append({"cutoff": c, "approval_rate": a.mean(), "bad_rate_approved": yv[a].mean() if a.any() else np.nan,
                    "bads_avoided_pct": 1 - yv[a].sum() / yv.sum(),
                    "expected_loss_approved": el[a].sum(), "realized_loss_approved": actual_loss[a].sum()})
    cut = pd.DataFrame(cut).round(4)
    cut.to_csv(RES / "cutoff_strategy.csv", index=False)
    # recommended cut-off: highest approval with approved bad rate <= half of the portfolio bad rate... choose
    target_bad = yv.mean() / 2
    ok = cut[cut["bad_rate_approved"] <= target_bad]
    rec = ok.iloc[0] if len(ok) else cut.iloc[-1]
    results["recommended_cutoff"] = {
        "target_bad_rate": round(float(target_bad), 4), "cutoff": int(rec["cutoff"]),
        "approval_rate": float(rec["approval_rate"]), "bad_rate_approved": float(rec["bad_rate_approved"]),
        "bads_avoided_pct": float(rec["bads_avoided_pct"]),
        "loss_reduction_pct": round(float(1 - rec["realized_loss_approved"] / actual_loss.sum()), 4),
    }

    # ---- 6. Score bands
    bands = pd.cut(s_te, [-np.inf, 520, 560, 600, 640, 680, np.inf],
                   labels=["<520", "520-559", "560-599", "600-639", "640-679", "680+"], right=False)
    band_tbl = pd.DataFrame({"band": bands, "y": yv, "pd": p_lr_te}).groupby("band", observed=True).agg(
        n=("y", "size"), bad_rate=("y", "mean"), avg_predicted_pd=("pd", "mean")).round(4)
    band_tbl["share"] = (band_tbl["n"] / band_tbl["n"].sum()).round(4)
    band_tbl.to_csv(RES / "score_bands.csv")

    # ---- Figures
    plot_all(iv, y_te, p_lr_te, p_gb_te, s_te, cut, coefs, results)

    (RES / "metrics.json").write_text(json.dumps(results, indent=2, default=float))
    print("\n" + json.dumps(results, indent=2, default=float))
    print("\nScore bands (test):\n", band_tbl)
    print("\nGains table (scorecard, test):\n", gains)


def plot_all(iv, y, p_lr, p_gb, score, cut, coefs, res):
    plt.rcParams.update({"figure.dpi": 130, "axes.spines.top": False, "axes.spines.right": False})
    blue, orange = "#2a6fdb", "#e8833a"

    # IV
    fig, ax = plt.subplots(figsize=(7, 6))
    s = iv["IV"].sort_values()
    ax.barh(s.index, s.values, color=[blue if v >= IV_MIN else "#bbb" for v in s.values])
    ax.axvline(IV_MIN, ls="--", c="grey", lw=1)
    ax.set_xlabel("Information Value")
    ax.set_title("Feature predictive power (IV)")
    fig.tight_layout(); fig.savefig(FIG / "information_value.png"); plt.close(fig)

    # ROC
    fig, ax = plt.subplots(figsize=(5.5, 5))
    for p, name, col in [(p_lr, "Logistic scorecard", blue), (p_gb, "Gradient boosting", orange)]:
        f, t, _ = roc_curve(y, p)
        ax.plot(f, t, c=col, label=f"{name} (AUC {roc_auc_score(y, p):.3f})")
    ax.plot([0, 1], [0, 1], c="grey", ls="--", lw=1)
    ax.set_xlabel("False positive rate"); ax.set_ylabel("True positive rate"); ax.set_title("ROC – test set")
    ax.legend(loc="lower right"); fig.tight_layout(); fig.savefig(FIG / "roc_curve.png"); plt.close(fig)

    # KS
    fig, ax = plt.subplots(figsize=(6, 4.5))
    yv = np.asarray(y)
    order = np.argsort(score)
    sc, yy = score[order], yv[order]
    cb, cg = np.cumsum(yy) / yy.sum(), np.cumsum(1 - yy) / (1 - yy).sum()
    i = np.argmax(np.abs(cb - cg))
    ax.plot(sc, cb, c=orange, label="Cumulative bads")
    ax.plot(sc, cg, c=blue, label="Cumulative goods")
    ax.vlines(sc[i], cg[i], cb[i], colors="k", linestyles=":", label=f"KS = {abs(cb[i]-cg[i]):.3f} @ score {sc[i]:.0f}")
    ax.set_xlabel("Credit score"); ax.set_ylabel("Cumulative share"); ax.set_title("KS separation – scorecard")
    ax.legend(); fig.tight_layout(); fig.savefig(FIG / "ks_curve.png"); plt.close(fig)

    # Calibration
    fig, ax = plt.subplots(figsize=(5.5, 5))
    for p, name, col in [(p_lr, "Logistic scorecard", blue), (p_gb, "Gradient boosting", orange)]:
        d = pd.DataFrame({"p": p, "y": yv})
        d["bin"] = pd.qcut(d["p"], 10, duplicates="drop")
        g = d.groupby("bin", observed=True).mean()
        ax.plot(g["p"], g["y"], "o-", c=col, label=name)
    m = max(p_lr.max(), p_gb.max()) * 0.9
    ax.plot([0, m], [0, m], c="grey", ls="--", lw=1)
    ax.set_xlabel("Predicted PD (decile mean)"); ax.set_ylabel("Observed default rate"); ax.set_title("Calibration – test set")
    ax.legend(); fig.tight_layout(); fig.savefig(FIG / "calibration.png"); plt.close(fig)

    # Score distribution
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    bins = np.linspace(np.percentile(score, 0.5), np.percentile(score, 99.5), 40)
    ax.hist(score[yv == 0], bins, alpha=0.6, density=True, color=blue, label="Non-default")
    ax.hist(score[yv == 1], bins, alpha=0.6, density=True, color=orange, label="Default")
    ax.axvline(res["recommended_cutoff"]["cutoff"], c="k", ls="--", lw=1, label="Recommended cut-off")
    ax.set_xlabel("Credit score"); ax.set_title("Score distribution by outcome"); ax.legend()
    fig.tight_layout(); fig.savefig(FIG / "score_distribution.png"); plt.close(fig)

    # Cut-off trade-off
    fig, ax1 = plt.subplots(figsize=(6.5, 4.5))
    ax1.plot(cut["cutoff"], cut["approval_rate"] * 100, c=blue, label="Approval rate")
    ax1.set_xlabel("Score cut-off"); ax1.set_ylabel("Approval rate (%)", color=blue)
    ax2 = ax1.twinx()
    ax2.plot(cut["cutoff"], cut["bad_rate_approved"] * 100, c=orange, label="Bad rate of approved")
    ax2.set_ylabel("Bad rate among approved (%)", color=orange)
    ax2.spines["right"].set_visible(True)
    ax1.axvline(res["recommended_cutoff"]["cutoff"], c="k", ls="--", lw=1)
    ax1.set_title("Approval vs. risk trade-off")
    fig.tight_layout(); fig.savefig(FIG / "cutoff_tradeoff.png"); plt.close(fig)


if __name__ == "__main__":
    main()
