import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import textwrap

# ------------------------------------------------
# PAGE CONFIGURATION
# ------------------------------------------------

st.set_page_config(
    page_title="Pricelytics AI",
    page_icon="📊",
    layout="wide"
)

import os
import time
from google import genai
from google.genai import types

# ------------------------------------------------
# GEMINI CHATBOT SETTINGS
# ------------------------------------------------

# Tried in order. If the first is overloaded (503), the next one is used.
# Fastest first: the Lite model answers quickly, the others are backups.
GEMINI_MODELS = [
    "gemini-3.5-flash-lite",
    "gemini-3.8-flash",
    "gemini-3.6-flash",
]

BASE_PROMPT = """
You are PriceBot, the assistant inside the Pricelytics AI web app.
Answer only about pricing, price elasticity, Double Machine Learning,
revenue, profit and how to use this app. If asked anything else, politely
say you can only help with pricing topics.

Facts about this project (use these exact numbers, never invent others):
- Data: Dunnhumby Complete Journey retail data, soft drinks category
  (historical US prices; the INR scenarios in the app are hypothetical).
- Method: Double Machine Learning (EconML) with measured controls.
- DML elasticity: -1.512 (95% CI -1.675 to -1.349).
- Other estimates: naive -0.211, within-product -2.670,
  within-product + controls -1.914.
- Validation: placebo test 0.005 (CI -0.068 to 0.078); synthetic test
  recovered -1.950 vs true -2.000.
- Optimizer: demand = (new_price/current_price)^elasticity, price limited
  to +/-20% of the current price, maximizes profit given a user-entered cost.
- Limitations: unobserved confounders may remain; results are model-based
  estimates, not guaranteed outcomes.

Style: friendly, plain language, under 120 words, no made-up statistics.
"""


def get_api_key():
    try:
        return st.secrets["GEMINI_API_KEY"]
    except Exception:
        return os.getenv("GEMINI_API_KEY")


@st.cache_resource
def get_client():
    key = get_api_key()
    return genai.Client(api_key=key) if key else None


def ask_gemini(messages):
    """messages = st.session_state.floating_messages. Returns text or None."""
    client = get_client()
    if client is None:
        st.session_state["gemini_status"] = (
            "No API key found (checked st.secrets and the GEMINI_API_KEY "
            "environment variable)."
        )
        return None

    # Add the latest optimizer result, if the user has run one
    system_prompt = BASE_PROMPT
    last = st.session_state.get("last_result")
    if last:
        system_prompt += (
            f"\nLatest optimizer run: current price Rs {last['current']:.2f}, "
            f"cost Rs {last['cost']:.2f}, recommended price "
            f"Rs {last['recommended']:.2f}, demand change "
            f"{last['demand']:+.2f}%, profit change {last['profit']:+.2f}%."
        )

    # Convert chat history to Gemini format (roles are "user" / "model")
    contents = [
        types.Content(
            role="user" if m["role"] == "user" else "model",
            parts=[types.Part.from_text(text=m["content"])],
        )
        for m in messages[1:][-6:]       # skip greeting, keep last 6 turns
    ]

    # "low" thinking = much faster replies; a token cap keeps answers short
    config = types.GenerateContentConfig(
        system_instruction=system_prompt,
        temperature=0.3,
        max_output_tokens=800,
        thinking_config=types.ThinkingConfig(thinking_level="low"),
    )
    plain_config = types.GenerateContentConfig(
        system_instruction=system_prompt,
        temperature=0.3,
        max_output_tokens=800,
    )

    last_error = None
    for model in GEMINI_MODELS:
        for attempt in range(2):                 # 1 retry per model
            try:
                response = client.models.generate_content(
                    model=model,
                    contents=contents,
                    config=config,
                )
                st.session_state["gemini_status"] = (
                    f"OK - last answer came from Gemini ({model})."
                )
                return response.text
            except Exception as e:
                last_error = e
                print(f"Gemini error ({model}, try {attempt + 1}):", e)
                if "thinking" in str(e).lower():
                    config = plain_config        # model rejects thinking setting
                    continue
                busy = any(s in str(e) for s in ("503", "429", "UNAVAILABLE"))
                if busy and attempt == 0:
                    time.sleep(1.5)              # wait, then retry same model
                    continue
                break                            # otherwise try next model

    st.session_state["gemini_status"] = f"Gemini error: {last_error}"
    return None


def rule_based_answer(q):
    """Old rule-based chatbot, kept as a fallback when Gemini is unavailable."""
    if "elasticity" in q:

        answer = (
            "Price elasticity measures how demand changes "
            "when product prices change.\n\n"
            "Our DML model estimates elasticity at **-1.512**.\n\n"
            "A 1% price increase is associated with an "
            "approximately 1.512% decrease in demand, "
            "under the model assumptions."
        )

    elif "dml" in q or "machine learning" in q:

        answer = (
            "Double Machine Learning (DML) is a causal "
            "machine learning method.\n\n"
            "It estimates the relationship between price "
            "and demand while adjusting for measured "
            "control variables."
        )

    elif "recommend" in q or "optimal price" in q:

        answer = (
            "The example recommended price is **₹204**.\n\n"
            "Current selling price: ₹170\n\n"
            "Assumed product cost: ₹102\n\n"
            "This recommendation reaches the upper "
            "20% optimization boundary."
        )

    elif "increase" in q or "decrease" in q:

        answer = (
            "Based on our estimated elasticity of -1.512, "
            "a 1% price increase is associated with an "
            "approximately 1.512% decrease in demand, "
            "under the model assumptions."
        )

    elif "profit" in q:

        answer = (
            "Profit estimation considers selling price, "
            "assumed product cost and estimated demand."
        )

    elif "revenue" in q:

        answer = (
            "Revenue = Selling Price × Quantity Sold.\n\n"
            "Price changes can affect both selling price "
            "and quantity demanded."
        )

    elif "hello" in q or "hi" in q:

        answer = (
            "Hello! 👋 Welcome to Pricelytics AI.\n\n"
            "How can I help you today?"
        )

    else:

        answer = (
            "I can help you with price elasticity, "
            "Double Machine Learning, price optimization, "
            "revenue and profit analysis.\n\n"
            "Please try one of the suggested questions."
        )

    return answer

# ------------------------------------------------
# CUSTOM CSS
# ------------------------------------------------

st.markdown("""
<style>

/* Main website background */
.stApp {
    background-color: #FFF7FA;
}

/* Main text */
.stApp p,
.stApp li,
.stApp label {
    color: #35212A;
}

/* Headings */
.stApp h1 {
    color: #741B42 !important;
    font-weight: 800;
}

.stApp h2,
.stApp h3 {
    color: #8B3158 !important;
    font-weight: 700;
}

/* Sidebar */
section[data-testid="stSidebar"] {
    background-color: #701C3C !important;
}

section[data-testid="stSidebar"] * {
    color: white !important;
}

/* Top header - remove black background */
header[data-testid="stHeader"] {
    background-color: #FFF7FA !important;
}

/* Toolbar */
div[data-testid="stToolbar"] {
    background-color: #FFF7FA !important;
}

/* Metric cards */
div[data-testid="stMetric"] {
    background-color: white !important;
    padding: 20px;
    border-radius: 12px;
    border: 1px solid #E8C8D5;
}

div[data-testid="stMetricLabel"] {
    color: #6B4555 !important;
}

div[data-testid="stMetricValue"] {
    color: #741B42 !important;
}

/* Buttons */
.stButton > button {
    background-color: #842B50 !important;
    color: #FFFFFF !important;
    border: none !important;
    border-radius: 9px !important;
    padding: 10px 24px !important;
    font-weight: 700 !important;
}

.stButton > button p,
.stButton > button span {
    color: #FFFFFF !important;
}

.stButton > button:hover {
    background-color: #A33D65 !important;
    color: white !important;
}

/* Input fields */
.stNumberInput input {
    background-color: white !important;
    color: #35212A !important;
}

/* Success message */
div[data-testid="stAlert"][data-baseweb="notification"] {
    background-color: #E4F3E9 !important;
    border: 1px solid #A8D5B5 !important;
}

div[data-testid="stAlert"] p {
    color: #174D32 !important;
}

/* Data tables */
.stDataFrame {
    background-color: white;
}

/* Horizontal lines */
hr {
    border-color: #E8C8D5 !important;
}

</style>
""", unsafe_allow_html=True)


# ------------------------------------------------
# SIDEBAR
# ------------------------------------------------

st.sidebar.title("📊 Pricelytics AI")

st.sidebar.write("Intelligent Causal Price Analysis")

page = st.sidebar.radio(
    "Navigation",
    [
        "Home",
        "Price Optimization",
        "DML Analysis",
    ]
)

st.sidebar.markdown("---")
st.sidebar.caption("Pricelytics AI | 2026")

# ------------------------------------------------
# MODEL PARAMETERS
# ------------------------------------------------

ELASTICITY = -1.512
CI_LOW = -1.675
CI_HIGH = -1.349
MAX_CHANGE = 0.20

# ------------------------------------------------
# HOME PAGE
# ------------------------------------------------

if page == "Home":

    import textwrap

    # HERO SECTION

    st.html("""
        <div style="
            background: linear-gradient(120deg, #701C3C, #A33D65);
            padding: 55px 45px;
            border-radius: 22px;
            margin-bottom: 30px;
            box-shadow: 0 8px 25px rgba(112,28,60,0.18);
        ">

            <div style="
                color: #FFDCE9;
                font-size: 14px;
                letter-spacing: 3px;
                font-weight: 600;
            ">
                INTELLIGENT PRICING PLATFORM
            </div>

            <h1 style="
                color: white !important;
                font-size: 48px;
                margin-top: 18px;
                margin-bottom: 10px;
            ">
                Pricelytics AI
            </h1>

            <p style="
                color: #FFEAF1 !important;
                font-size: 19px;
                max-width: 750px;
                line-height: 1.7;
            ">
                Transforming pricing decisions through causal machine
                learning, demand intelligence and AI-powered analytics.
            </p>

            <div style="
                margin-top: 25px;
                color: white;
                font-size: 14px;
            ">
                ✦ Causal AI &nbsp;&nbsp; ✦ Price Intelligence
                &nbsp;&nbsp; ✦ Smart Optimization
            </div>

        </div>
    """)

# ------------------------------------------------
# INTRODUCTION
# ------------------------------------------------

    st.markdown("## Welcome to Pricelytics AI")

    st.html("""
        <p style="
            color: #765563;
            font-size: 16px;
            line-height: 1.8;
        ">
            Pricelytics AI is an intelligent pricing analysis system
            designed to understand how product price changes influence
            customer demand. Using Double Machine Learning, it estimates
            price elasticity and generates data-driven pricing scenarios.
        </p>
    """)

    st.markdown("<br>", unsafe_allow_html=True)

    # ------------------------------------------------
    # STATISTICS
    # ------------------------------------------------

    st.markdown("### 📊 Model Overview")

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric(
        label="DML Elasticity",
        value="-1.512"
       )

    with col2:
        st.metric(
            label="Confidence Level",
            value="95%"
        )

    with col3:
        st.metric(
            label="Price Adjustment",
            value="±20%"
        )

    with col4:
        st.metric(
            label="Analysis Category",
            value="Soft Drinks"
        )

    st.markdown("<br>", unsafe_allow_html=True)

    # ------------------------------------------------
    # FEATURE CARDS
    # ------------------------------------------------

    st.markdown("### ✨ Platform Capabilities")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.html("""
            <div style="
                background: #FFFFFF;
                padding: 25px;
                border-radius: 16px;
                border: 1px solid #E8C8D5;
                min-height: 190px;
                box-shadow: 0 4px 15px rgba(112,28,60,0.06);
            ">
                <div style="font-size: 32px;">🧠</div>
                <h3 style="color: #741B42;">
                    Causal AI Analysis
                </h3>
                <p style="color: #765563; line-height: 1.6;">
                    Estimate the relationship between product prices
                    and customer demand using Double Machine Learning.
                </p>
            </div>
        """)

    with col2:
        st.html("""
            <div style="
                background: #FFFFFF;
                padding: 25px;
                border-radius: 16px;
                border: 1px solid #E8C8D5;
                min-height: 190px;
                box-shadow: 0 4px 15px rgba(112,28,60,0.06);
            ">
                <div style="font-size: 32px;">💰</div>
                <h3 style="color: #741B42;">
                    Smart Optimization
                </h3>
                <p style="color: #765563; line-height: 1.6;">
                    Simulate different selling prices and compare
                    estimated demand, revenue and profit.
                </p>
            </div>
        """)

    with col3:
        st.html("""
            <div style="
                background: #FFFFFF;
                padding: 25px;
                border-radius: 16px;
                border: 1px solid #E8C8D5;
                min-height: 190px;
                box-shadow: 0 4px 15px rgba(112,28,60,0.06);
            ">
                <div style="font-size: 32px;">📈</div>
                <h3 style="color: #741B42;">
                    Visual Analytics
                </h3>
                <p style="color: #765563; line-height: 1.6;">
                    Understand pricing patterns through analytical
                    charts, model comparisons and visual insights.
                </p>
            </div>
        """)

    st.markdown("<br>", unsafe_allow_html=True)

    # ------------------------------------------------
    # HOW IT WORKS
    # ------------------------------------------------

    st.markdown("### ⚙️ How Pricelytics AI Works")

    steps = [
        ("01", "Data Processing",
         "Analyze historical retail transaction data."),

        ("02", "Causal Estimation",
         "Estimate price elasticity using DML."),

        ("03", "Price Simulation",
         "Evaluate different pricing scenarios."),

        ("04", "Optimization",
         "Generate a model-based price recommendation.")
    ]

    cols = st.columns(4)

    for col, (number, title, description) in zip(cols, steps):

        with col:
            st.html(f"""
                <div style="
                    background: #F9E8EF;
                    padding: 22px 15px;
                    border-radius: 15px;
                    text-align: center;
                    min-height: 165px;
                    border-bottom: 4px solid #842B50;
                ">
                    <div style="
                        color: #A33D65;
                        font-size: 28px;
                        font-weight: 800;
                    ">
                        {number}
                    </div>

                    <h4 style="color: #741B42;">
                        {title}
                    </h4>

                    <p style="
                        color: #765563;
                        font-size: 13px;
                        line-height: 1.5;
                    ">
                        {description}
                    </p>
                </div>
            """)

    st.markdown("<br>", unsafe_allow_html=True)

    # ------------------------------------------------
    # PROJECT NOTE
    # ------------------------------------------------

    st.html("""
        <div style="
            background: #FFFFFF;
            border-left: 5px solid #842B50;
            padding: 22px;
            border-radius: 10px;
            border: 1px solid #E8C8D5;
        ">
            <h3 style="color: #741B42;">
                💡 Our Technology
            </h3>

            <p style="color: #765563; line-height: 1.7;">
                Built using Python, Machine Learning, Double Machine
                Learning, Streamlit, Pandas and NumPy.
            </p>
        </div>
    """)

    st.markdown("<br>", unsafe_allow_html=True)


# ------------------------------------------------
# PRICE OPTIMIZATION PAGE
# ------------------------------------------------

elif page == "Price Optimization":

    # PAGE HEADER

    st.html("""
        <div style="
            background: linear-gradient(120deg, #701C3C, #A33D65);
            padding: 35px;
            border-radius: 18px;
            margin-bottom: 25px;
        ">
            <div style="
                color: #FFDCE9;
                font-size: 13px;
                letter-spacing: 3px;
            ">
                INTELLIGENT PRICING ENGINE
            </div>

            <h1 style="
                color: white !important;
                font-size: 38px;
                margin: 12px 0;
            ">
                Price Optimization
            </h1>

            <p style="
                color: #FFEAF1;
                font-size: 16px;
            ">
                Discover pricing opportunities through
                causal demand estimation and intelligent analytics.
            </p>
        </div>
    """)

    st.markdown("### 📝 Product Information")

    st.write(
        "Enter your product details to explore different pricing scenarios."
    )

    col1, col2 = st.columns(2)

    with col1:
        current_price = st.number_input(
            "Current Selling Price (₹)",
            min_value=0.01,
            value=170.0,
            step=1.0
        )

    with col2:
        product_cost = st.number_input(
            "Product Cost (₹)",
            min_value=0.01,
            value=102.0,
            step=1.0
        )

    st.markdown("<br>", unsafe_allow_html=True)

    if st.button("🚀 Optimize Price", use_container_width=True):

        if product_cost >= current_price:

            st.error(
                "Product cost must be lower than the current selling price."
            )

        else:

            # PRICE SIMULATION

            changes = [-0.10, -0.05, 0.05, 0.10]

            results = []

            for change in changes:

                new_price = current_price * (1 + change)

                units = (new_price / current_price) ** ELASTICITY

                revenue = units * new_price / current_price

                profit = (
                    units * (new_price - product_cost)
                    / (current_price - product_cost)
                )

                results.append({
                    "Change": f"{change:+.0%}",
                    "Price (₹)": round(new_price, 2),
                    "Demand Change (%)": round((units - 1) * 100, 2),
                    "Revenue Change (%)": round((revenue - 1) * 100, 2),
                    "Profit Change (%)": round((profit - 1) * 100, 2)
                })

            df = pd.DataFrame(results)

            st.markdown("---")

            st.markdown("### 📊 Optimization Results")

            # PRICE RANGE

            prices = np.linspace(
                current_price * 0.80,
                current_price * 1.20,
                10001
            )

            prices = prices[prices > product_cost]

            # ESTIMATED DEMAND

            demand_index = (
                prices / current_price
            ) ** ELASTICITY

            # ESTIMATED REVENUE

            revenue_index = (
                demand_index * prices / current_price
            )

            # ESTIMATED PROFIT

            profit_index = (
                demand_index
                * (prices - product_cost)
                / (current_price - product_cost)
            )

            # RECOMMENDED PRICE

            best_index = np.argmax(profit_index)

            recommended_price = prices[best_index]

            recommended_demand = demand_index[best_index]
            recommended_revenue = revenue_index[best_index]
            recommended_profit = profit_index[best_index]

            st.session_state["last_result"] = {
                "current": current_price,
                "cost": product_cost,
                "recommended": float(recommended_price),
                "demand": float((recommended_demand - 1) * 100),
                "profit": float((recommended_profit - 1) * 100),
            }

            # RESULT CARDS

            st.html("""
<h3 style="
    color: #741B42;
    font-size: 23px;
    font-weight: 700;
    margin-top: 20px;
    margin-bottom: 15px;
">
    Key Performance Indicators
</h3>
""")

            col1, col2, col3, col4 = st.columns(4)

            with col1:
                st.metric(
                    "Current Price",
                    f"₹{current_price:.2f}"
                )

            with col2:
                st.metric(
                    "Recommended Price",
                    f"₹{recommended_price:.2f}"
                )

            with col3:
                st.metric(
                    "Demand Change",
                    f"{(recommended_demand - 1) * 100:+.2f}%"
                )

            with col4:
                st.metric(
                    "Profit Change",
                    f"{(recommended_profit - 1) * 100:+.2f}%"
                )

            # RECOMMENDATION

            st.markdown("---")

            st.html(f"""
                <div style="
                    background: #F9E8EF;
                    border-left: 6px solid #842B50;
                    padding: 22px;
                    border-radius: 12px;
                ">
                    <h3 style="color: #741B42;">
                        ✨ AI Price Recommendation
                    </h3>

                    <h1 style="
                        color: #701C3C !important;
                        font-size: 38px;
                    ">
                        ₹{recommended_price:.2f}
                    </h1>

                    <p style="color: #765563;">
                        Current selling price: ₹{current_price:.2f}
                        <br>
                        Assumed product cost: ₹{product_cost:.2f}
                        <br>
                        Recommended price adjustment:
                        {((recommended_price / current_price) - 1) * 100:+.2f}%
                    </p>
                </div>
            """)

            # BOUNDARY WARNING

                        # BOUNDARY WARNING

            if np.isclose(
                recommended_price,
                current_price * 1.20
            ):
                st.html("""
                <div style="
                    background-color: #FFF0D9;
                    color: #754500;
                    border-left: 6px solid #D99A32;
                    padding: 16px 20px;
                    border-radius: 10px;
                    font-size: 16px;
                    font-weight: 500;
                    margin: 15px 0;
                ">
                    ⚠️ The recommendation reached the upper 20% boundary.
                    This is a constrained optimum, not proof of the
                    unrestricted optimum.
                </div>
                """)

            elif np.isclose(
                recommended_price,
                prices.min()
            ):
                st.html("""
                <div style="
                    background-color: #FFF0D9;
                    color: #754500;
                    border-left: 6px solid #D99A32;
                    padding: 16px 20px;
                    border-radius: 10px;
                    font-size: 16px;
                    margin: 15px 0;
                ">
                    ⚠️ The recommendation reached the lower feasible
                    price boundary.
                </div>
                """)

            # SIMULATION TABLE

            st.markdown("---")

            st.markdown("### 📋 Price Simulation Details")

            st.dataframe(
                df,
                use_container_width=True,
                hide_index=True
            )

            # CONFIDENCE INTERVAL

            def get_recommendation(elasticity):

                demand = (
                    prices / current_price
                ) ** elasticity

                estimated_profit = (
                    demand
                    * (prices - product_cost)
                    / (current_price - product_cost)
                )

                return float(prices[np.argmax(estimated_profit)])

            recommendation_low = get_recommendation(CI_LOW)
            recommendation_high = get_recommendation(CI_HIGH)

            st.markdown("---")

            st.markdown("### 🎯 Confidence Interval Analysis")

            ci_min = min(
                recommendation_low,
                recommendation_high
            )

            ci_max = max(
                recommendation_low,
                recommendation_high
            )

            st.html(f"""
<div style="
    background-color: #FCEAF0;
    color: #741B42;
    border-left: 6px solid #8B3158;
    padding: 16px 20px;
    border-radius: 10px;
    font-size: 16px;
    font-weight: 600;
    margin: 15px 0;
">
    🎯 Recommended price range across elasticity confidence limits:
    ₹{ci_min:.2f} – ₹{ci_max:.2f}
</div>
""")

            # INTERACTIVE CHART TABS

            st.markdown("---")

            st.markdown("### 📈 Interactive Pricing Analytics")

            tab1, tab2, tab3 = st.tabs([
                "📉 Demand Analysis",
                "💰 Revenue Analysis",
                "📊 Profit Analysis"
            ])

            # DEMAND CHART

            with tab1:

                st.write(
                    "Estimated demand changes as the selling price changes."
                )

                fig, ax = plt.subplots(figsize=(10, 4))

                ax.plot(
                    prices,
                    (demand_index - 1) * 100,
                    linewidth=2.5,
                    label="Estimated Demand"
                )

                ax.axvline(
                    recommended_price,
                    linestyle="--",
                    linewidth=2,
                    label="Recommended Price"
                )

                ax.axhline(0, linestyle=":", alpha=0.6)

                ax.set_xlabel("Selling Price (₹)")
                ax.set_ylabel("Demand Change (%)")
                ax.set_title("Price vs Estimated Demand")

                ax.grid(alpha=0.2)
                ax.legend()

                st.pyplot(fig, use_container_width=True)

                plt.close(fig)

            # REVENUE CHART

            with tab2:

                st.write(
                    "Compare estimated revenue across different price levels."
                )

                fig, ax = plt.subplots(figsize=(10, 4))

                ax.plot(
                    prices,
                    (revenue_index - 1) * 100,
                    linewidth=2.5,
                    label="Estimated Revenue"
                )

                ax.axvline(
                    recommended_price,
                    linestyle="--",
                    linewidth=2,
                    label="Recommended Price"
                )

                ax.axhline(0, linestyle=":", alpha=0.6)

                ax.set_xlabel("Selling Price (₹)")
                ax.set_ylabel("Revenue Change (%)")
                ax.set_title("Price vs Estimated Revenue")

                ax.grid(alpha=0.2)
                ax.legend()

                st.pyplot(fig, use_container_width=True)

                plt.close(fig)

            # PROFIT CHART

            with tab3:

                st.write(
                    "Compare estimated profit under the assumed product cost."
                )

                fig, ax = plt.subplots(figsize=(10, 4))

                ax.plot(
                    prices,
                    (profit_index - 1) * 100,
                    linewidth=2.5,
                    label="Estimated Profit"
                )

                ax.axvline(
                    recommended_price,
                    linestyle="--",
                    linewidth=2,
                    label="Recommended Price"
                )

                ax.axhline(0, linestyle=":", alpha=0.6)

                ax.set_xlabel("Selling Price (₹)")
                ax.set_ylabel("Profit Change (%)")
                ax.set_title("Price vs Estimated Profit")

                ax.grid(alpha=0.2)
                ax.legend()

                st.pyplot(fig, use_container_width=True)

                plt.close(fig)

            # DISCLAIMER

            st.markdown("---")

            st.caption(
                "Note: Product cost is user-assumed. Demand estimates "
                "use the historical DML elasticity model. The INR "
                "scenario is hypothetical because the original dataset "
                "contains historical US retail prices. Results are "
                "model-based estimates, not guaranteed business outcomes."
            )


# ------------------------------------------------
# DML ANALYSIS PAGE
# ------------------------------------------------

elif page == "DML Analysis":

    # HEADER

    st.html("""
<div style="
    background:linear-gradient(120deg,#701C3C,#A64D70);
    padding:30px;
    border-radius:18px;
    margin-bottom:25px;
    box-shadow:0 6px 18px rgba(112,28,60,0.15);
">
    <h1 style="
        color:#FFFFFF !important;
        margin:0;
        font-weight:750;
    ">
        📊 CAUSAL MACHINE LEARNING ENGINE
    </h1>

    <p style="
        color:#FFFFFF !important;
        font-size:16px;
        margin-top:10px;
    ">
        Understanding price sensitivity through Double Machine Learning.
    </p>
</div>
""")

    st.markdown(
        "### Double Machine Learning Analysis"
    )

    st.write(
        "This analysis compares different approaches to estimating "
        "price elasticity and evaluates the performance of the DML model."
    )

    # ------------------------------------------------
    # KEY METRICS
    # ------------------------------------------------

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric(
            "DML Elasticity",
            "-1.512"
        )

    with col2:
        st.metric(
            "Lower Confidence Limit",
            "-1.675"
        )

    with col3:
        st.metric(
            "Upper Confidence Limit",
            "-1.349"
        )

    st.divider()

    # ------------------------------------------------
    # INTERPRETATION
    # ------------------------------------------------

    st.html("""
    <div style="
        background:#EAF6EE;
        color:#245C38;
        padding:20px;
        border-left:6px solid #4A9B67;
        border-radius:12px;
        margin:15px 0;
    ">
        <h3 style="color:#245C38;margin-top:0;">
            📌 Model Interpretation
        </h3>
        <p style="font-size:16px;">
            The DML model estimates price elasticity at
            <b>-1.512</b>.
        </p>
        <p style="font-size:15px;">
            This means a 1% price increase is associated with
            approximately a 1.512% decrease in demand,
            under the model assumptions and measured controls.
        </p>
    </div>
    """)

    # ------------------------------------------------
    # MODEL COMPARISON
    # ------------------------------------------------

    st.subheader("📊 Comparison of Elasticity Estimates")

    st.write(
        "The following chart compares four methods used "
        "to estimate price elasticity."
    )

    models = [
        "Naive Regression",
        "Within-Product Regression",
        "Within-Product + Controls",
        "Double Machine Learning"
    ]

    elasticities = [
        -0.211,
        -2.670,
        -1.914,
        -1.512
    ]

    fig, ax = plt.subplots(figsize=(11, 5.5))

    bars = ax.barh(
        models,
        elasticities,
        height=0.65
    )

    for bar, value in zip(bars, elasticities):

        y_position = bar.get_y() + bar.get_height() / 2

        if abs(value) < 0.4:
            ax.text(
                value - 0.07,
                y_position,
                f"{value:.3f}",
                va="center",
                ha="right",
                fontsize=11,
                fontweight="bold",
                color="#35212A"
            )
        else:
            ax.text(
                value + 0.08,
                y_position,
                f"{value:.3f}",
                va="center",
                ha="left",
                fontsize=11,
                fontweight="bold",
                color="white"
            )

    ax.set_title(
        "Comparison of Elasticity Estimates",
        fontsize=17,
        fontweight="bold",
        pad=18
    )

    ax.set_xlabel(
        "Price Elasticity",
        fontsize=12
    )

    ax.set_xlim(-3.1, 0.2)

    ax.invert_yaxis()

    ax.grid(
        axis="x",
        linestyle="--",
        alpha=0.25
    )

    ax.set_axisbelow(True)

    plt.tight_layout()

    st.pyplot(fig, use_container_width=True)

    plt.close(fig)

    # ------------------------------------------------
    # MODEL COMPARISON TABLE
    # ------------------------------------------------

    st.subheader("📋 Model Comparison Table")

    comparison_data = {
        "Estimation Method": [
            "Naive Regression",
            "Within-Product Regression",
            "Within-Product + Controls",
            "Double Machine Learning"
        ],
        "Elasticity": [
            -0.211,
            -2.670,
            -1.914,
            -1.512
        ],
        "Lower 95% CI": [
            -0.244,
            -2.820,
            -2.067,
            -1.675
        ],
        "Upper 95% CI": [
            -0.178,
            -2.519,
            -1.762,
            -1.349
        ]
    }

    comparison_df = pd.DataFrame(comparison_data)

    st.dataframe(
        comparison_df,
        use_container_width=True,
        hide_index=True
    )

    st.divider()

    # ------------------------------------------------
    # MODEL VALIDATION
    # ------------------------------------------------

    st.subheader("🧪 Model Validation")

    col1, col2 = st.columns(2)

    with col1:

        st.html("""
        <div style="
            background:#FCEAF0;
            padding:22px;
            border-radius:14px;
            border-left:5px solid #8B3158;
        ">
            <h3 style="color:#741B42;">
                Placebo Test
            </h3>
            <h1 style="color:#741B42;">
                0.005
            </h1>
            <p style="color:#59404B;">
                Confidence Interval:
                -0.068 to 0.078
            </p>
            <p style="color:#59404B;">
                The estimate is close to zero, as expected
                when price information is shuffled.
            </p>
        </div>
        """)

    with col2:

        st.html("""
        <div style="
            background:#FCEAF0;
            padding:22px;
            border-radius:14px;
            border-left:5px solid #8B3158;
        ">
            <h3 style="color:#741B42;">
                Synthetic Data Test
            </h3>
            <h1 style="color:#741B42;">
                -1.950
            </h1>
            <p style="color:#59404B;">
                Known synthetic value: -2.000
            </p>
            <p style="color:#59404B;">
                The model successfully recovers a value
                close to the known synthetic elasticity.
            </p>
        </div>
        """)

    st.divider()

    # ------------------------------------------------
    # RESEARCH LIMITATIONS
    # ------------------------------------------------

    st.subheader("📚 Research Limitations")

    st.html("""
    <div style="
        background:#FFF4E5;
        color:#754500;
        padding:20px;
        border-radius:12px;
        border-left:6px solid #D99A32;
    ">
        <h3 style="color:#754500;">
            Important Considerations
        </h3>

        <ul>
            <li>The model adjusts for measured control variables.</li>
            <li>Unobserved confounding factors may still exist.</li>
            <li>The dataset contains historical US retail transactions.</li>
            <li>INR price optimization scenarios are hypothetical.</li>
            <li>Model estimates should not be treated as guaranteed
            real-world outcomes.</li>
        </ul>
    </div>
    """)

    st.divider()

    st.caption(
        "Pricelytics AI | Double Machine Learning | "
        "Historical Retail Data Analysis"
    )


# ------------------------------------------------
# FLOATING PRICELYTICS AI CHATBOT
# ------------------------------------------------

# CHATBOT DESIGN

st.html("""
<style>

/* CIRCULAR CHATBOT POSITION */

div[data-testid="stPopover"] {
    position: fixed !important;
    left: 22px !important;
    bottom: 22px !important;
    top: auto !important;
    right: auto !important;
    width: 58px !important;
    height: 58px !important;
    z-index: 999999 !important;
}

/* CIRCULAR BUTTON */

div[data-testid="stPopover"] > button {
    width: 58px !important;
    min-width: 58px !important;
    max-width: 58px !important;
    height: 58px !important;
    min-height: 58px !important;
    padding: 0 !important;

    border-radius: 50% !important;
    border: 2px solid #FFFFFF !important;

    background: linear-gradient(135deg, #701C3C, #A64D70) !important;

    color: #FFFFFF !important;
    font-size: 25px !important;

    display: flex !important;
    align-items: center !important;
    justify-content: center !important;

    box-shadow: 0 5px 18px rgba(112,28,60,0.35) !important;
}

/* REMOVE EXTRA BUTTON TEXT SPACE */

div[data-testid="stPopover"] > button p {
    color: #FFFFFF !important;
    margin: 0 !important;
}

/* HOVER EFFECT */

div[data-testid="stPopover"] > button:hover {
    transform: scale(1.08) !important;
    background: #A64D70 !important;
}


/* CHATBOT LIGHT THEME */

div[data-testid="stPopoverBody"] {
    background-color: #FFF7FA !important;
    color: #35212A !important;
    border: 1px solid #E8C8D5 !important;
    border-radius: 18px !important;
}

/* Chatbot content background */
div[data-testid="stPopoverBody"] > div {
    background-color: #FFF7FA !important;
    color: #35212A !important;
}

/* Headings */
div[data-testid="stPopoverBody"] h1,
div[data-testid="stPopoverBody"] h2,
div[data-testid="stPopoverBody"] h3 {
    color: #741B42 !important;
}

/* Paragraphs and descriptions */
div[data-testid="stPopoverBody"] p,
div[data-testid="stPopoverBody"] label {
    color: #35212A !important;
}

/* Input field */
div[data-testid="stPopoverBody"] input {
    background-color: #FFFFFF !important;
    color: #35212A !important;
    border: 1px solid #D9A9BC !important;
}

/* Keep chatbot buttons burgundy */
div[data-testid="stPopoverBody"] button {
    background-color: #8B3158 !important;
    color: #FFFFFF !important;
    border: none !important;
}

/* Suggested question text – white */
div[data-testid="stPopoverBody"] button,
div[data-testid="stPopoverBody"] button p,
div[data-testid="stPopoverBody"] button span {
    color: #FFFFFF !important;
}


</style>
""")

# CHATBOT WINDOW

with st.popover("💬"):

    # HEADER

    st.markdown("""
    <div style="
        background:#FCEAF0;
        padding:15px;
        border-radius:12px;
        margin-bottom:12px;
    ">
        <h3 style="color:#741B42; margin:0;">
            💬 Pricelytics AI
        </h3>
        <p style="color:#59404B; margin:5px 0 0 0; font-size:13px;">
            Your intelligent pricing assistant
        </p>
    </div>
    """, unsafe_allow_html=True)

    # SUGGESTED QUESTIONS

    st.markdown("### 💡 Suggested Questions")

    suggestions = [
        "What is price elasticity?",
        "Explain Double Machine Learning.",
        "What is the recommended price?",
        "How does price increase affect demand?",
        "How is profit calculated?",
        "What is revenue?"
    ]

    if "floating_messages" not in st.session_state:
        st.session_state.floating_messages = [
            {
                "role": "assistant",
                "content": (
                    "Hi! Welcome to Pricelytics AI. 👋\n\n"
                    "How can I assist you today?"
                )
            }
        ]

    selected_question = None

    col1, col2 = st.columns(2)

    for i, question in enumerate(suggestions):

        with (col1 if i % 2 == 0 else col2):

            if st.button(
                question,
                key=f"floating_suggestion_{i}",
                use_container_width=True
            ):
                selected_question = question

    st.divider()

    # DISPLAY CONVERSATION

    for msg in st.session_state.floating_messages:

        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    # INPUT

    with st.form("floating_chat_form", clear_on_submit=True):

        user_input = st.text_input(
            "Ask a question",
            placeholder="Type your question..."
        )

        send = st.form_submit_button(
            "Send",
            use_container_width=True
        )

    # PROCESS QUESTION

    question_to_answer = None

    if selected_question:
        question_to_answer = selected_question

    elif send and user_input.strip():
        question_to_answer = user_input.strip()

    if question_to_answer:

        st.session_state.floating_messages.append({
            "role": "user",
            "content": question_to_answer
        })

        with st.spinner("PriceBot is thinking..."):
            answer = ask_gemini(st.session_state.floating_messages)

        if answer is None:                       # fallback
            answer = rule_based_answer(question_to_answer.lower())

        st.session_state.floating_messages.append({
            "role": "assistant",
            "content": answer
        })

        st.rerun()

    # STATUS (debug line - remove once Gemini works)

    st.caption(
        "Bot status: "
        + st.session_state.get("gemini_status", "no question asked yet")
    )

    # CLEAR CHAT

    st.divider()

    if st.button(
        "🔄 Restart Conversation",
        key="floating_clear",
        use_container_width=True
    ):

        st.session_state.floating_messages = [
            {
                "role": "assistant",
                "content": (
                    "Hi! Welcome to Pricelytics AI. 👋\n\n"
                    "How can I assist you today?"
                )
            }
        ]

        st.rerun()


# ------------------------------------------------
# FOOTER
# ------------------------------------------------

st.markdown("---")

st.markdown("""
<div style="
    text-align: center;
    color: #741B42;
    font-size: 15px;
    font-weight: 600;
    padding: 20px;
    border-top: 1px solid #E8C8D5;
    margin-top: 30px;
">
    © 2026 Pricelytics AI | Intelligent Causal Price Analysis
</div>
""", unsafe_allow_html=True)