"""Predict a policyholder's annual claim cost."""
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score
from src.analytics import approved

FEATURES = ["age", "bmi", "smoker", "gender_M", "region", "plan"]


def build_dataset(policyholders, claims):
    cost = approved(claims).groupby("policy_id")["claim_amount"].sum().rename("annual_cost")
    df = policyholders.merge(cost, on="policy_id", how="left").fillna({"annual_cost": 0})
    df["gender_M"] = (df["gender"] == "M").astype(int)
    X = pd.get_dummies(df[FEATURES], columns=["region", "plan"])
    return X, df["annual_cost"]


def train(policyholders, claims):
    X, y = build_dataset(policyholders, claims)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=42)
    model = Ridge(alpha=1.0).fit(Xtr, ytr)
    pred = model.predict(Xte)
    metrics = {"MAE": round(mean_absolute_error(yte, pred), 2), "R2": round(r2_score(yte, pred), 3)}
    return model, list(X.columns), metrics


def predict_cost(model, columns, age, bmi, smoker, gender, region, plan):
    row = dict.fromkeys(columns, 0)
    row.update({"age": age, "bmi": bmi, "smoker": int(smoker), "gender_M": int(gender == "M")})
    for key in (f"region_{region}", f"plan_{plan}"):
        if key in row:
            row[key] = 1
    return round(float(model.predict(pd.DataFrame([row])[columns])[0]), 2)
