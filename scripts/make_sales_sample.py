"""Write the made-up "messy sales" sample used to show off the file cleanup.

It is deliberately untidy: currency and percent text, US-style dates, blank rows,
"N/A" cells and a duplicated column name.

    uv run python scripts/make_sales_sample.py
"""

from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(__file__).parents[1] / "src/data_visualizer/data/sales_messy.csv"

REGIONS = {"West": 1.25, "East": 1.1, "Central": 0.9, "South": 1.0}
PRODUCTS = {"Laptop": 1150.0, "Monitor": 260.0, "Keyboard": 75.0, "Headset": 120.0, "Dock": 210.0}
REPS = [
    "A. Patel",
    "J. Rivera",
    "M. Chen",
    "S. Okafor",
    "L. Novak",
    "D. Kim",
    "R. Silva",
    "T. Berg",
]


def main() -> None:
    rng = np.random.default_rng(7)
    n = 1500
    dates = pd.Timestamp("2024-01-01") + pd.to_timedelta(rng.integers(0, 730, n), unit="D")
    region = rng.choice(list(REGIONS), n, p=[0.3, 0.3, 0.2, 0.2])
    product = rng.choice(list(PRODUCTS), n, p=[0.2, 0.25, 0.25, 0.2, 0.1])
    season = 1 + 0.25 * (dates.month.isin([11, 12]))
    units = np.maximum(1, rng.poisson(6 * season * pd.Series(region).map(REGIONS).to_numpy()))
    price = pd.Series(product).map(PRODUCTS).to_numpy() * rng.uniform(0.95, 1.05, n)
    discount = rng.choice([0, 0, 0, 5, 10, 15, 20], n)
    revenue = units * price * (1 - discount / 100)

    rows = pd.DataFrame(
        {
            "Order Date": dates.strftime("%m/%d/%Y"),
            "Region": region,
            "Product": product,
            "Sales Rep": rng.choice(REPS, n),
            "Units": units.astype(str),
            "Unit Price": [f"${p:,.2f}" for p in price],
            "Discount": [f"{d}%" for d in discount],
            "Revenue": [f"${r:,.2f}" for r in revenue],
            "Notes": rng.choice(["", "", "", "rush order", "repeat customer", "N/A"], n),
        }
    ).sort_values("Order Date", key=lambda s: pd.to_datetime(s, format="%m/%d/%Y"))
    rows.loc[rows.sample(25, random_state=1).index, "Units"] = "N/A"

    lines = rows.to_csv(index=False).splitlines()
    lines[0] = lines[0].replace("Notes", "Revenue")  # a second "Revenue" header
    for i in sorted(rng.choice(range(5, len(lines)), 12, replace=False), reverse=True):
        lines.insert(i, ",,,,,,,,")
    OUT.write_text("\n".join(["", *lines]) + "\n")


if __name__ == "__main__":
    main()
