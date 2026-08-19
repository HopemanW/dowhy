# Technology-Driven Intermediation as a Causal DAG (DoWhy)

Zhiguo He's financial-intermediation research repeatedly distinguishes **information**, **intermediary balance-sheet capacity**, and **market structure**. This example makes those mechanisms explicit in a causal graph.

## Question

> What is the total causal effect of intermediary information-technology adoption on loan pricing when technology works through both screening quality and the intermediation channel?

The DAG contains:

```text
IT adoption
   ├──> signal quality ──> loan spread
   │          └─────────> intermediation share ──> loan spread
   └────────────────────────────────────────────> loan spread

balance-sheet capacity, bank size, borrower risk, and market competition
enter as economically motivated causes/confounders.
```

The point is not merely to obtain a predictive model. It is to force a distinction between:

- **total effects** of technology,
- **mediated effects** through information quality,
- **mediated effects** through intermediation,
- confounding by balance-sheet capacity and market structure.

## Run

```bash
python economics_applications/zhiguo_he_intermediation/tech_intermediation_dag.py
```

The example uses `CausalModel`, identifies a backdoor estimand, estimates it with linear regression, and runs a random-common-cause refutation.

## Research extension

A serious empirical version could use a quasi-experimental technology shock and then ask:

1. Does technology improve signal quality?
2. Does better information increase or decrease intermediation?
3. Is the effect different when intermediary risk-bearing capacity is scarce?
4. How much of the observed spread response is direct versus mediated?
5. Do equilibrium responses by competing lenders invalidate a unit-level DAG?

That last question matters: a DAG is useful for the empirical causal structure, while the broader market-equilibrium mechanism may require a structural model.

## Why this belongs in DoWhy

The economic value is the **explicit causal architecture**. The graph encodes the theory before estimation and makes assumptions inspectable, rather than letting a flexible prediction algorithm silently substitute for identification.

This is an **inspired application, not a replication** and does not imply author endorsement.

References:
- https://zhiguohe.net/publications/research/
- https://www.pywhy.org/dowhy/
