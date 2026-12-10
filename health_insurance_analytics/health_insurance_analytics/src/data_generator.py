"""Generate synthetic policyholder and claims data."""
import numpy as np
import pandas as pd

REGIONS = ["North", "South", "East", "West"]
PLANS = {"Basic": 5000, "Standard": 7000, "Premium": 9000}
CLAIM_TYPES = ["Outpatient", "Inpatient", "Surgery", "Pharmacy", "Emergency"]


def generate_policyholders(n=1000, seed=42):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({
        "policy_id": np.arange(1, n + 1),
        "age": rng.integers(18, 80, n),
        "gender": rng.choice(["M", "F"], n),
        "region": rng.choice(REGIONS, n),
        "bmi": np.round(rng.normal(26, 4.5, n).clip(15, 45), 1),
        "smoker": rng.choice([0, 1], n, p=[0.8, 0.2]),
        "plan": rng.choice(list(PLANS), n, p=[0.4, 0.4, 0.2]),
    })
    df["annual_premium"] = df["plan"].map(PLANS) + df["age"] * 60 + df["smoker"] * 2500
    return df


def generate_claims(policyholders, seed=42):
    rng = np.random.default_rng(seed + 1)
    rows, claim_id = [], 1
    for _, p in policyholders.iterrows():
        lam = 0.5 + p.age / 40 + p.smoker * 0.8 + (p.bmi > 30) * 0.5
        for _ in range(rng.poisson(lam)):
            ctype = rng.choice(CLAIM_TYPES, p=[0.4, 0.15, 0.1, 0.3, 0.05])
            base = {"Outpatient": 800, "Inpatient": 6000, "Surgery": 12000,
                    "Pharmacy": 400, "Emergency": 3500}[ctype]
            amount = base * rng.lognormal(0, 0.5) * (1 + p.age / 150 + p.smoker * 0.3)
            rows.append({
                "claim_id": claim_id,
                "policy_id": p.policy_id,
                "claim_type": ctype,
                "claim_date": pd.Timestamp("2024-01-01") + pd.Timedelta(days=int(rng.integers(0, 365))),
                "claim_amount": round(amount, 2),
                "status": rng.choice(["Approved", "Rejected", "Pending"], p=[0.82, 0.10, 0.08]),
            })
            claim_id += 1
    return pd.DataFrame(rows)
