"""Pricelytics AI - Stage 5: baseline regressions vs Double Machine Learning."""
from pathlib import Path
import numpy as np
import pandas as pd
import statsmodels.api as sm
from econml.dml import LinearDML
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GroupKFold

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "processed" / "soft_drinks_weekly.csv"
CONTROLS = ["DISPLAY_SHARE", "MAILER_SHARE", "LOG_TRAFFIC", "OTHER_LOG_PRICE", "WEEK_NO"]

df = pd.read_csv(DATA)


def within(data, col):
    """Remove each product's own average, so products are compared only with themselves."""
    return data[col] - data.groupby("PRODUCT_ID")[col].transform("mean")


def slope(y, x, weeks):
    """Regression of y on x (first column of x = price), errors clustered by week."""
    fit = sm.OLS(y, sm.add_constant(x)).fit(cov_type="cluster", cov_kwds={"groups": weeks})
    low, high = fit.conf_int().iloc[1]
    return fit.params.iloc[1], low, high


def dml(data, y_col="LOG_QUANTITY", t_col="LOG_PRICE"):
    y = within(data, y_col).to_numpy()
    t = within(data, t_col).to_numpy()
    w = pd.DataFrame({c: data[c] if c == "WEEK_NO" else within(data, c) for c in CONTROLS})
    forest = RandomForestRegressor(n_estimators=200, min_samples_leaf=20, n_jobs=-1, random_state=42)
    model = LinearDML(model_y=forest, model_t=forest, cv=GroupKFold(5), random_state=42)
    # Whole weeks are held out together during cross-fitting
    model.fit(y, t, X=None, W=w, groups=data["WEEK_NO"], cache_values=True)
    y_res, t_res = model.residuals_[0], model.residuals_[1]
    return slope(y_res.ravel(), pd.DataFrame({"t": t_res.ravel()}), data["WEEK_NO"])


def show(name, result):
    est, low, high = result
    print(f"{name:<38}{est:>8.3f}   95% CI [{low:.3f}, {high:.3f}]")


weeks = df["WEEK_NO"]
print("\nELASTICITY ESTIMATES (soft drinks)")
show("1. Naive regression", slope(df["LOG_QUANTITY"], df[["LOG_PRICE"]], weeks))
show("2. Within-product regression", slope(within(df, "LOG_QUANTITY"),
     pd.DataFrame({"p": within(df, "LOG_PRICE")}), weeks))
x = pd.DataFrame({c: within(df, c) for c in ["LOG_PRICE"] + CONTROLS})
show("3. Within-product + controls (linear)", slope(within(df, "LOG_QUANTITY"), x, weeks))
print("Running DML (a few minutes)...")
show("4. Double Machine Learning", dml(df))

print("\nCHECKS")
rng = np.random.default_rng(42)
fake = df.copy()
fake["LOG_PRICE"] = fake.groupby("PRODUCT_ID")["LOG_PRICE"].transform(lambda s: rng.permutation(s.to_numpy()))
show("Placebo: shuffled price (expect ~0)", dml(fake))

known = df.copy()
known["LOG_QUANTITY"] = (-2.0 * within(df, "LOG_PRICE") + 3 * df["DISPLAY_SHARE"]
                         + 0.5 * df["LOG_TRAFFIC"] + rng.normal(0, 0.5, len(df)))
show("Synthetic: true value is -2.0", dml(known))