import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from src import data_generator as gen, analytics as an


def _data():
    p = gen.generate_policyholders(200)
    return p, gen.generate_claims(p)


def test_kpis():
    p, c = _data()
    k = an.summary_kpis(p, c)
    assert k["policyholders"] == 200 and k["loss_ratio_pct"] > 0


def test_age_groups_and_plans():
    p, c = _data()
    assert not an.claims_by_age_group(p, c).empty
    assert set(an.loss_ratio_by_plan(p, c)["plan"]) == {"Basic", "Standard", "Premium"}


def test_fraud_flags_are_outliers():
    _, c = _data()
    assert (an.flag_suspicious_claims(c, 3.0)["z_score"] > 3.0).all()
