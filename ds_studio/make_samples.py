"""Generate the messy sample datasets used for demos and tests (run once: python make_samples.py)."""
import os

import numpy as np
import pandas as pd

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "sample_data")
os.makedirs(OUT, exist_ok=True)
rng = np.random.RandomState(7)


def employee(n=600):
    dept = rng.choice(["Sales", "IT", "HR", "Finance", "Support"], n, p=[.3, .25, .1, .15, .2])
    age = rng.randint(21, 62, n)
    tenure = np.clip(age - 21 - rng.randint(0, 12, n), 0, None)
    income = (2500 + 110 * tenure + rng.normal(0, 600, n) + np.where(dept == "IT", 900, 0)).round(0)
    overtime = rng.choice(["Yes", "No"], n, p=[.3, .7])
    sat = rng.randint(1, 5, n)
    p = 1 / (1 + np.exp(-(-1.2 + .9 * (overtime == "Yes") - .5 * (sat - 2.5) - .03 * tenure)))
    left = np.where(rng.rand(n) < p, "Yes", "No")
    df = pd.DataFrame({"employee_id": np.arange(1000, 1000 + n), "age": age.astype(float), "department": dept,
                       "monthly_income": income, "tenure_years": tenure, "overtime": overtime, "satisfaction": sat,
                       "hire_date": pd.to_datetime("2024-12-31") - pd.to_timedelta(tenure * 365 + rng.randint(0, 300, n), unit="D"),
                       "comments": [f"Employee feedback number {i} with some free text that is long enough to be treated as text" for i in range(n)],
                       "left_company": left})
    df.loc[rng.choice(n, 40, replace=False), "age"] = np.nan
    df.loc[rng.choice(n, 30, replace=False), "monthly_income"] = np.nan
    df.loc[rng.choice(n, 6, replace=False), "monthly_income"] = 250000      # outliers
    df["department"] = df["department"].astype(object)
    idx = rng.choice(n, 25, replace=False)
    df.loc[idx[:12], "department"] = df.loc[idx[:12], "department"].str.lower()
    df.loc[idx[12:], "department"] = " " + df.loc[idx[12:], "department"] + " "
    df.loc[rng.choice(n, 10, replace=False), "overtime"] = "N/A"
    df = pd.concat([df, df.sample(15, random_state=1)], ignore_index=True)    # duplicates
    df["hire_date"] = df["hire_date"].dt.strftime("%Y-%m-%d")
    return df


def houses(n=500):
    area = rng.randint(45, 320, n).astype(float)
    rooms = np.clip((area / 45).round() + rng.randint(-1, 2, n), 1, 9)
    city = rng.choice(["Cairo", "Giza", "Alexandria", "Assiut", "Luxor"], n)
    base = {"Cairo": 1.3, "Giza": 1.15, "Alexandria": 1.2, "Assiut": .8, "Luxor": .75}
    price = (area * 9000 * np.array([base[c] for c in city]) + rng.normal(0, 60000, n)).round(-2)
    df = pd.DataFrame({"area_m2": area, "rooms": rooms, "city": city, "age_years": rng.randint(0, 40, n).astype(float),
                       "has_garage": rng.choice(["yes", "no"], n), "price": price})
    df.loc[rng.choice(n, 35, replace=False), "area_m2"] = np.nan
    df.loc[rng.choice(n, 20, replace=False), "city"] = np.nan
    df.loc[rng.choice(n, 4, replace=False), "price"] *= 8
    return pd.concat([df, df.sample(10, random_state=2)], ignore_index=True)


def churn_new(n=450):
    """A brand-new dataset (never used while developing) to demonstrate dataset independence."""
    plan = rng.choice(["Basic", "Standard", "Premium"], n, p=[.5, .3, .2])
    months = rng.randint(1, 72, n)
    charge = np.select([plan == "Basic", plan == "Standard"], [20, 45], 80) + rng.normal(0, 5, n)
    tickets = rng.poisson(1.5, n)
    p = 1 / (1 + np.exp(-(-0.5 + .35 * tickets - .04 * months + .01 * charge)))
    df = pd.DataFrame({"customer": [f"C{i:04d}" for i in range(n)], "subscription": plan, "months_active": months,
                       "monthly_charge": charge.round(2), "support_tickets": tickets,
                       "region": rng.choice(["North", "South", "East", "West"], n),
                       "churned": np.where(rng.rand(n) < p, 1, 0)})
    df.loc[rng.choice(n, 25, replace=False), "monthly_charge"] = np.nan
    return df


if __name__ == "__main__":
    employee().to_csv(os.path.join(OUT, "employee_attrition_sample.csv"), index=False)
    with pd.ExcelWriter(os.path.join(OUT, "house_prices_sample.xlsx")) as w:
        houses().to_excel(w, sheet_name="listings", index=False)
        pd.DataFrame({"note": ["Prices in EGP", "Synthetic demo data"]}).to_excel(w, sheet_name="readme", index=False)
    churn_new().to_csv(os.path.join(OUT, "NEW_customer_churn_unseen.csv"), index=False)
    print("samples written to", OUT)
