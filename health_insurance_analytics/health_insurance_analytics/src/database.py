"""SQLite helpers."""
import sqlite3
import pandas as pd

DB_PATH = "data/insurance.db"


def save(policyholders, claims, db_path=DB_PATH):
    with sqlite3.connect(db_path) as con:
        policyholders.to_sql("policyholders", con, if_exists="replace", index=False)
        claims.to_sql("claims", con, if_exists="replace", index=False)


def load(db_path=DB_PATH):
    with sqlite3.connect(db_path) as con:
        p = pd.read_sql("SELECT * FROM policyholders", con)
        c = pd.read_sql("SELECT * FROM claims", con, parse_dates=["claim_date"])
    return p, c
