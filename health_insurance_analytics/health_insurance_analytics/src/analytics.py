"""Core analytics functions."""
import pandas as pd


def approved(claims):
    return claims[claims["status"] == "Approved"]


def summary_kpis(policyholders, claims):
    paid = approved(claims)["claim_amount"].sum()
    premium = policyholders["annual_premium"].sum()
    return {
        "policyholders": len(policyholders),
        "total_claims": len(claims),
        "total_premium": round(premium, 2),
        "total_paid": round(paid, 2),
        "loss_ratio_pct": round(paid / premium * 100, 2),
        "avg_claim": round(claims["claim_amount"].mean(), 2),
        "rejection_rate_pct": round((claims["status"] == "Rejected").mean() * 100, 2),
    }


def merged(policyholders, claims):
    return claims.merge(policyholders, on="policy_id")


def claims_by(policyholders, claims, column):
    m = approved(merged(policyholders, claims))
    return (m.groupby(column)["claim_amount"]
              .agg(claims="count", total="sum", average="mean").round(2).reset_index())


def claims_by_age_group(policyholders, claims):
    m = approved(merged(policyholders, claims)).copy()
    m["age_group"] = pd.cut(m["age"], [17, 29, 39, 49, 59, 69, 120],
                            labels=["18-29", "30-39", "40-49", "50-59", "60-69", "70+"])
    return (m.groupby("age_group", observed=True)["claim_amount"]
              .agg(claims="count", total="sum", average="mean").round(2).reset_index())


def monthly_trend(claims):
    c = approved(claims).copy()
    c["month"] = c["claim_date"].dt.to_period("M").astype(str)
    return c.groupby("month")["claim_amount"].sum().round(2).reset_index()


def loss_ratio_by_plan(policyholders, claims):
    paid = approved(merged(policyholders, claims)).groupby("plan")["claim_amount"].sum()
    prem = policyholders.groupby("plan")["annual_premium"].sum()
    out = pd.DataFrame({"premium": prem, "paid": paid}).fillna(0)
    out["loss_ratio_pct"] = (out["paid"] / out["premium"] * 100).round(2)
    return out.reset_index()


def flag_suspicious_claims(claims, z_threshold=3.0):
    """Flag claims whose amount is an outlier within its claim type (z-score)."""
    c = claims.copy()
    g = c.groupby("claim_type")["claim_amount"]
    c["z_score"] = ((c["claim_amount"] - g.transform("mean")) / g.transform("std")).round(2)
    return c[c["z_score"] > z_threshold].sort_values("z_score", ascending=False)


def top_claimants(policyholders, claims, n=10):
    t = (approved(claims).groupby("policy_id")["claim_amount"]
         .agg(claims="count", total="sum").round(2).reset_index())
    return t.merge(policyholders, on="policy_id").sort_values("total", ascending=False).head(n)
