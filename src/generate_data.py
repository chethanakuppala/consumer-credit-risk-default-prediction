"""
Generate a realistic synthetic consumer-credit dataset.

The schema mirrors common public credit datasets (e.g. "Give Me Some Credit",
Lending Club): bureau delinquency counts, revolving utilization, debt-to-income,
income, credit history, plus loan-level fields needed for expected loss.

A latent "financial stress" factor drives several correlated features, and the
default flag is drawn from a non-linear logit of those features plus noise, so
the modelling problem behaves like real credit data (imperfect separation,
skewed distributions, missing values, ~8% bad rate).
"""
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 42
N = 60_000


def generate(n: int = N, seed: int = SEED) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    # Latent borrower stress (unobserved): higher = riskier
    stress = rng.normal(0, 1, n)

    age = np.clip(rng.normal(44, 13, n) - 2.5 * stress, 21, 85).round().astype(int)

    # Income: lognormal, lower for stressed borrowers, rises with age to ~50
    age_effect = -0.0006 * (age - 50) ** 2
    annual_income = np.exp(rng.normal(11.0, 0.55, n) - 0.18 * stress + age_effect)
    annual_income = np.clip(annual_income, 12_000, 600_000).round(-2)

    employment_years = np.clip(
        rng.gamma(2.0, 3.5, n) * np.clip((age - 18) / 30, 0.2, 1.5) - 0.8 * stress, 0, 40
    ).round(1)

    # Ownership more likely with age and lower stress
    home_ownership = np.where(
        rng.uniform(size=n) < 1 / (1 + np.exp(-(0.06 * (age - 38) - 0.5 * stress))),
        np.where(rng.uniform(size=n) < 0.75, "MORTGAGE", "OWN"),
        "RENT",
    )

    credit_history_months = np.clip(
        (age - 18) * 12 * rng.beta(4, 2, n) - 10 * stress, 6, 720
    ).round().astype(int)

    # Revolving utilization: beta-distributed, a few >1 (over limit)
    util_a = np.exp(0.5 + 0.55 * stress)
    revolving_utilization = rng.beta(util_a, 3.0) * 1.15
    revolving_utilization = np.round(np.clip(revolving_utilization, 0, 1.6), 4)

    num_open_credit_lines = rng.poisson(np.clip(8 + 0.8 * stress + 0.03 * (age - 40), 1, None))
    num_real_estate_loans = rng.poisson(np.where(home_ownership == "MORTGAGE", 1.2, 0.15))
    inquiries_6m = rng.poisson(np.exp(0.0 + 0.45 * stress))

    # Delinquency history, strongly driven by stress
    times_30_59_late = rng.poisson(np.exp(-1.6 + 0.85 * stress))
    times_60_89_late = rng.poisson(np.exp(-2.6 + 0.95 * stress))
    times_90_late = rng.poisson(np.exp(-3.0 + 1.05 * stress))

    monthly_debt = annual_income / 12 * np.clip(rng.normal(0.28 + 0.07 * stress, 0.1, n), 0.01, 1.2)
    debt_to_income = np.round(monthly_debt / (annual_income / 12), 4)

    loan_purpose = rng.choice(
        ["debt_consolidation", "credit_card", "home_improvement", "auto", "medical", "small_business", "other"],
        size=n, p=[0.38, 0.20, 0.10, 0.10, 0.06, 0.06, 0.10],
    )
    loan_amount = np.clip(annual_income * rng.uniform(0.05, 0.45, n), 1_000, 40_000).round(-2)
    term_months = rng.choice([36, 60], size=n, p=[0.7, 0.3])

    # ---- True default process (12-month default) ----
    purpose_risk = pd.Series(loan_purpose).map({
        "debt_consolidation": 0.10, "credit_card": 0.0, "home_improvement": -0.15,
        "auto": -0.20, "medical": 0.25, "small_business": 0.55, "other": 0.15,
    }).to_numpy()
    logit = (
        -4.05
        + 1.9 * np.minimum(revolving_utilization, 1.2) ** 1.5
        + 0.55 * np.log1p(times_30_59_late)
        + 0.75 * np.log1p(times_60_89_late)
        + 1.05 * np.log1p(times_90_late)
        + 1.3 * np.clip(debt_to_income - 0.35, 0, None)
        - 0.35 * np.log(annual_income / 60_000)
        - 0.018 * (age - 45) + 0.00035 * (age - 45) ** 2
        - 0.0012 * credit_history_months
        + 0.13 * inquiries_6m
        - 0.025 * employment_years
        + 0.25 * (home_ownership == "RENT")
        + 0.30 * (term_months == 60)
        + purpose_risk
        + 0.45 * stress  # residual unobserved risk
        + rng.normal(0, 0.35, n)
    )
    pd_true = 1 / (1 + np.exp(-logit))
    default_12m = rng.binomial(1, pd_true)

    df = pd.DataFrame({
        "customer_id": np.arange(1, n + 1),
        "age": age,
        "annual_income": annual_income,
        "employment_years": employment_years,
        "home_ownership": home_ownership,
        "credit_history_months": credit_history_months,
        "revolving_utilization": revolving_utilization,
        "debt_to_income": debt_to_income,
        "num_open_credit_lines": num_open_credit_lines,
        "num_real_estate_loans": num_real_estate_loans,
        "inquiries_6m": inquiries_6m,
        "times_30_59_late": times_30_59_late,
        "times_60_89_late": times_60_89_late,
        "times_90_late": times_90_late,
        "loan_purpose": loan_purpose,
        "loan_amount": loan_amount,
        "term_months": term_months,
        "default_12m": default_12m,
    })

    # Realistic missingness: income not verified for ~9%, employment for ~5%
    miss_inc = rng.uniform(size=n) < 0.06 + 0.04 * (stress > 0.5)
    df.loc[miss_inc, "annual_income"] = np.nan
    df.loc[rng.uniform(size=n) < 0.05, "employment_years"] = np.nan
    return df


if __name__ == "__main__":
    out = Path(__file__).resolve().parents[1] / "data" / "credit_data.csv"
    out.parent.mkdir(exist_ok=True)
    df = generate()
    df.to_csv(out, index=False)
    print(f"Wrote {len(df):,} rows to {out}")
    print(f"Default rate: {df.default_12m.mean():.2%}")
    print(df.isna().mean().loc[lambda s: s > 0].round(3))
