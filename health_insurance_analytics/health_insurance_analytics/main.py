"""CLI entry point.

Usage:
    python main.py generate [--n 1000]
    python main.py report
    python main.py predict --age 45 --bmi 31 --smoker 1 --gender M --region North --plan Standard
"""
import argparse
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src import analytics as an, database as db, data_generator as gen, models


def cmd_generate(a):
    os.makedirs("data", exist_ok=True)
    p = gen.generate_policyholders(a.n)
    c = gen.generate_claims(p)
    db.save(p, c)
    p.to_csv("data/policyholders.csv", index=False)
    c.to_csv("data/claims.csv", index=False)
    print(f"Generated {len(p)} policyholders and {len(c)} claims -> data/")


def cmd_report(_):
    os.makedirs("reports", exist_ok=True)
    p, c = db.load()
    print("=== KPIs ===")
    for k, v in an.summary_kpis(p, c).items():
        print(f"{k:22}: {v:,}")
    print("\n=== Loss ratio by plan ===\n", an.loss_ratio_by_plan(p, c).to_string(index=False))
    print("\n=== Claims by age group ===\n", an.claims_by_age_group(p, c).to_string(index=False))
    print("\n=== Suspicious claims (top 5) ===\n", an.flag_suspicious_claims(c).head(5).to_string(index=False))

    fig, ax = plt.subplots(1, 3, figsize=(16, 4))
    t = an.monthly_trend(c); ax[0].plot(t["month"], t["claim_amount"], marker="o"); ax[0].set_title("Monthly paid claims"); ax[0].tick_params(axis="x", rotation=60)
    r = an.claims_by(p, c, "region"); ax[1].bar(r["region"], r["total"]); ax[1].set_title("Paid claims by region")
    a_ = an.claims_by_age_group(p, c); ax[2].bar(a_["age_group"].astype(str), a_["average"]); ax[2].set_title("Avg claim by age group")
    plt.tight_layout(); plt.savefig("reports/summary.png", dpi=120)
    print("\nChart saved to reports/summary.png")


def cmd_predict(a):
    p, c = db.load()
    model, cols, m = models.train(p, c)
    print("Model metrics:", m)
    print("Predicted annual claim cost:",
          models.predict_cost(model, cols, a.age, a.bmi, a.smoker, a.gender, a.region, a.plan))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Health Insurance Analytics System")
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("generate"); g.add_argument("--n", type=int, default=1000); g.set_defaults(f=cmd_generate)
    sub.add_parser("report").set_defaults(f=cmd_report)
    pr = sub.add_parser("predict")
    pr.add_argument("--age", type=int, required=True); pr.add_argument("--bmi", type=float, required=True)
    pr.add_argument("--smoker", type=int, choices=[0, 1], required=True)
    pr.add_argument("--gender", choices=["M", "F"], required=True)
    pr.add_argument("--region", choices=gen.REGIONS, required=True)
    pr.add_argument("--plan", choices=list(gen.PLANS), required=True)
    pr.set_defaults(f=cmd_predict)
    args = ap.parse_args(); args.f(args)
