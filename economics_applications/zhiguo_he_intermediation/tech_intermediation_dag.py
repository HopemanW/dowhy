"""Causal DAG for technology-driven financial intermediation.

Inspired by Zhiguo He's work on technology-driven intermediation,
information acquisition, intermediary capacity, and credit-market competition.
This example emphasizes mechanism-aware causal modeling rather than prediction.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from dowhy import CausalModel


def simulate_intermediation_market(n: int = 10_000, seed: int = 13) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    bank_size = rng.normal(size=n)
    balance_sheet_capacity = rng.normal(size=n)
    market_competition = rng.uniform(size=n)
    borrower_risk = rng.normal(size=n)

    # Adoption responds to observables that also affect outcomes.
    latent = (
        0.55 * bank_size
        + 0.35 * balance_sheet_capacity
        + 0.25 * market_competition
        + rng.normal(scale=0.9, size=n)
    )
    it_adoption = (latent > np.median(latent)).astype(int)

    # Mechanism variables.
    signal_quality = (
        0.75 * it_adoption
        + 0.25 * bank_size
        + 0.15 * market_competition
        + rng.normal(scale=0.6, size=n)
    )
    intermediation_share = (
        0.50 * signal_quality
        + 0.30 * balance_sheet_capacity
        - 0.20 * borrower_risk
        + rng.normal(scale=0.7, size=n)
    )

    # Total effect of IT includes both improved screening and a change in the
    # intermediation channel.
    loan_spread = (
        -10 * it_adoption
        - 16 * signal_quality
        - 8 * intermediation_share
        + 30 * borrower_risk
        - 12 * balance_sheet_capacity
        - 8 * market_competition
        + 4 * bank_size
        + rng.normal(scale=22, size=n)
    )

    return pd.DataFrame(
        {
            "it_adoption": it_adoption,
            "signal_quality": signal_quality,
            "intermediation_share": intermediation_share,
            "loan_spread": loan_spread,
            "bank_size": bank_size,
            "balance_sheet_capacity": balance_sheet_capacity,
            "market_competition": market_competition,
            "borrower_risk": borrower_risk,
        }
    )


GRAPH = """
digraph {
    bank_size -> it_adoption;
    bank_size -> signal_quality;
    bank_size -> loan_spread;

    balance_sheet_capacity -> it_adoption;
    balance_sheet_capacity -> intermediation_share;
    balance_sheet_capacity -> loan_spread;

    market_competition -> it_adoption;
    market_competition -> signal_quality;
    market_competition -> loan_spread;

    borrower_risk -> intermediation_share;
    borrower_risk -> loan_spread;

    it_adoption -> signal_quality;
    it_adoption -> loan_spread;
    signal_quality -> intermediation_share;
    signal_quality -> loan_spread;
    intermediation_share -> loan_spread;
}
"""


def estimate_total_effect(df: pd.DataFrame):
    model = CausalModel(
        data=df,
        treatment="it_adoption",
        outcome="loan_spread",
        graph=GRAPH,
    )
    estimand = model.identify_effect(proceed_when_unidentifiable=False)
    estimate = model.estimate_effect(
        estimand,
        method_name="backdoor.linear_regression",
    )
    return model, estimand, estimate


if __name__ == "__main__":
    data = simulate_intermediation_market()
    model, estimand, estimate = estimate_total_effect(data)

    print(estimand)
    print("\nEstimated total effect of IT adoption on loan spreads:")
    print(estimate)

    # A simple robustness check available in DoWhy.
    refutation = model.refute_estimate(
        estimand,
        estimate,
        method_name="random_common_cause",
        random_seed=13,
    )
    print("\nRandom-common-cause refutation:")
    print(refutation)
