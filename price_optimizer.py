"""
Pricelytics AI - Stage 7
INR-Based Price Simulation and Optimization
"""

import numpy as np

# DML results for soft drinks
ELASTICITY = -1.512
CI_LOW = -1.675
CI_HIGH = -1.349

# Maximum permitted price movement
MAX_CHANGE = 0.20


# --------------------------------------------------
# 1. PRICE SIMULATION
# --------------------------------------------------

def simulate(price, new_price, cost, elasticity=ELASTICITY):

    units = (new_price / price) ** elasticity

    revenue = units * new_price / price

    baseline_profit = price - cost
    new_profit = units * (new_price - cost) / baseline_profit

    return {
        "units_%": (units - 1) * 100,
        "revenue_%": (revenue - 1) * 100,
        "profit_%": (new_profit - 1) * 100
    }


# --------------------------------------------------
# 2. PRICE OPTIMIZATION
# --------------------------------------------------

def recommend(price, cost, elasticity=ELASTICITY):

    prices = np.linspace(
        price * (1 - MAX_CHANGE),
        price * (1 + MAX_CHANGE),
        10001
    )

    prices = prices[prices > cost]

    if len(prices) == 0:
        raise ValueError(
            "No valid selling prices above product cost."
        )

    expected_units = (prices / price) ** elasticity

    expected_profit = (
        (prices - cost) * expected_units
    )

    best_index = np.argmax(expected_profit)

    best_price = float(prices[best_index])

    # Check whether recommendation reaches a boundary
    lower_limit = price * (1 - MAX_CHANGE)
    upper_limit = price * (1 + MAX_CHANGE)

    boundary_warning = (
        np.isclose(best_price, lower_limit, atol=0.001)
        or np.isclose(best_price, upper_limit, atol=0.001)
    )

    return best_price, boundary_warning


# --------------------------------------------------
# 3. MAIN PROGRAM
# --------------------------------------------------

if __name__ == "__main__":

    print("=" * 60)
    print("                 PRICELYTICS AI")
    print("             INR PRICE OPTIMIZATION")
    print("=" * 60)

    try:

        price = float(
            input("\nCurrent selling price (INR ₹): ")
        )

        cost = float(
            input("Product cost (INR ₹): ")
        )

        if price <= 0 or cost <= 0 or cost >= price:
            raise ValueError(
                "Price and cost must be positive, "
                "and cost must be below selling price."
            )

        # ------------------------------------------
        # PRICE SIMULATION
        # ------------------------------------------

        print("\n1. PRICE SIMULATION")
        print("-" * 60)

        print(
            f"{'Change':>8}"
            f"{'Price (₹)':>13}"
            f"{'Units %':>11}"
            f"{'Revenue %':>13}"
            f"{'Profit %':>12}"
        )

        for change in (-0.10, -0.05, 0.05, 0.10):

            new_price = price * (1 + change)

            if new_price <= cost:
                continue

            result = simulate(
                price,
                new_price,
                cost
            )

            print(
                f"{change:>+8.0%}"
                f"{new_price:>13.2f}"
                f"{result['units_%']:>11.1f}"
                f"{result['revenue_%']:>13.1f}"
                f"{result['profit_%']:>12.1f}"
            )

        # ------------------------------------------
        # OPTIMAL PRICE
        # ------------------------------------------

        print("\n2. PRICE RECOMMENDATION")
        print("-" * 60)

        best_price, warning = recommend(
            price,
            cost
        )

        print(f"Current price       : ₹{price:.2f}")
        print(f"Product cost        : ₹{cost:.2f}")
        print(f"Recommended price   : ₹{best_price:.2f}")

        if warning:
            print(
                "\nWARNING: Recommendation reached the "
                "20% price boundary."
            )
            print(
                "This is a constrained optimum, "
                "not proof of the unrestricted optimum."
            )

        # ------------------------------------------
        # CONFIDENCE INTERVAL ANALYSIS
        # ------------------------------------------

        print("\n3. CONFIDENCE INTERVAL ANALYSIS")
        print("-" * 60)

        low_price, _ = recommend(
            price,
            cost,
            CI_LOW
        )

        high_price, _ = recommend(
            price,
            cost,
            CI_HIGH
        )

        ci_min = min(low_price, high_price)
        ci_max = max(low_price, high_price)

        print(
            f"Recommended price range: "
            f"₹{ci_min:.2f} - ₹{ci_max:.2f}"
        )

        # ------------------------------------------
        # COMPLETION
        # ------------------------------------------

        print("\n" + "=" * 60)
        print("          OPTIMIZATION COMPLETED")
        print("=" * 60)

        print(
            "\nNote: Product cost is user-assumed. "
            "Results are model-based estimates."
        )

        print(
            "INR inputs are hypothetical scenarios; "
            "the original dataset contains historical "
            "US retail prices."
        )

    except ValueError as error:

        print("\nInput Error:", error)