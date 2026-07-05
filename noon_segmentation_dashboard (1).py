"""
================================================================================
 SBR — Customer Segmentation for Organisation Growth
 A Data-Driven Growth Dashboard for noon.com (Middle East E-Commerce)
================================================================================
Academic Deliverable: Demonstrates RFM Segmentation, Predictive LTV, Churn
Modeling, Cohort/Forecast Analysis, and North-Star-Metric funnel diagnostics
as decision-support tools for three real noon.com business problems:

    1. "Noon Minutes" cart abandonment driven by uncontextualized surge fees
    2. Dark-store stock-outs from city-wide (vs. hyper-local) inventory logic
    3. Margin erosion from blanket promotions vs. predictive LTV targeting

Author: Data Engineering / Streamlit refactor
Run with:  streamlit run noon_segmentation_dashboard.py
================================================================================
"""

import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime, timedelta

# ==============================================================================
# 0. PAGE CONFIG & NOON BRAND THEME
# ==============================================================================

st.set_page_config(
    page_title="noon.com | Customer Segmentation for Growth",
    page_icon="🟡",
    layout="wide",
    initial_sidebar_state="expanded",
)

NOON_YELLOW = "#FEEE00"
NOON_BLACK = "#000000"
NOON_DARK = "#1A1A1A"
NOON_GREY = "#4A4A4A"
NOON_LIGHT_GREY = "#F5F5F5"
NOON_WHITE = "#FFFFFF"
ACCENT_RED = "#E63946"      # at-risk / churn accent
ACCENT_GREEN = "#2ECC71"    # champions / healthy accent
ACCENT_BLUE = "#3D9BE9"     # informational accent

NOON_SEQUENTIAL = ["#FFF9C4", "#FFEE58", "#FDD835", "#F9A825", "#000000"]
NOON_DISCRETE = [NOON_YELLOW, NOON_BLACK, ACCENT_BLUE, ACCENT_GREEN, ACCENT_RED, NOON_GREY]

PLOTLY_TEMPLATE = "plotly_white"

CUSTOM_CSS = f"""
<style>
    .stApp {{
        background-color: {NOON_WHITE};
    }}
    section[data-testid="stSidebar"] {{
        background-color: {NOON_BLACK};
    }}
    section[data-testid="stSidebar"] * {{
        color: {NOON_WHITE} !important;
    }}
    div[data-baseweb="tab-list"] {{
        gap: 4px;
        background-color: {NOON_LIGHT_GREY};
        padding: 6px;
        border-radius: 10px;
    }}
    button[data-baseweb="tab"] {{
        background-color: transparent;
        border-radius: 8px;
        color: {NOON_BLACK};
        font-weight: 600;
    }}
    button[data-baseweb="tab"][aria-selected="true"] {{
        background-color: {NOON_YELLOW};
        color: {NOON_BLACK};
    }}
    div[data-testid="stMetric"] {{
        background-color: {NOON_LIGHT_GREY};
        border-left: 5px solid {NOON_YELLOW};
        border-radius: 8px;
        padding: 14px 16px;
    }}
    .hero-banner {{
        background: linear-gradient(90deg, {NOON_BLACK} 0%, {NOON_DARK} 100%);
        border-left: 8px solid {NOON_YELLOW};
        padding: 22px 28px;
        border-radius: 10px;
        margin-bottom: 18px;
    }}
    .hero-banner h1 {{
        color: {NOON_WHITE};
        margin: 0;
        font-size: 1.9rem;
    }}
    .hero-banner p {{
        color: {NOON_YELLOW};
        margin: 4px 0 0 0;
        font-size: 0.95rem;
    }}
    .problem-card {{
        background-color: {NOON_LIGHT_GREY};
        border-radius: 10px;
        padding: 16px 18px;
        border-top: 4px solid {NOON_YELLOW};
        margin-bottom: 14px;
    }}
    .problem-card h4 {{
        margin-top: 0;
        color: {NOON_BLACK};
    }}
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

# ==============================================================================
# 1. SYNTHETIC DATA PIPELINES (cached)
# ==============================================================================

NEIGHBORHOODS = [
    {"name": "Dubai Marina", "city": "Dubai", "lat": 25.0805, "lon": 55.1403},
    {"name": "Downtown Dubai", "city": "Dubai", "lat": 25.1972, "lon": 55.2744},
    {"name": "Jumeirah Village Circle", "city": "Dubai", "lat": 25.0587, "lon": 55.2058},
    {"name": "Deira", "city": "Dubai", "lat": 25.2697, "lon": 55.3095},
    {"name": "Al Barsha", "city": "Dubai", "lat": 25.1121, "lon": 55.2004},
    {"name": "Business Bay", "city": "Dubai", "lat": 25.1857, "lon": 55.2622},
    {"name": "Al Reem Island", "city": "Abu Dhabi", "lat": 24.4989, "lon": 54.4013},
    {"name": "Khalifa City", "city": "Abu Dhabi", "lat": 24.4231, "lon": 54.5836},
    {"name": "Al Nahda", "city": "Sharjah", "lat": 25.2934, "lon": 55.3667},
    {"name": "Muwaileh", "city": "Sharjah", "lat": 25.3287, "lon": 55.4506},
]

RFM_SEGMENT_ORDER = ["Champions", "Loyal Customers", "Promising", "At-Risk", "Hibernating"]

RFM_SEGMENT_COLORS = {
    "Champions": ACCENT_GREEN,
    "Loyal Customers": NOON_YELLOW,
    "Promising": ACCENT_BLUE,
    "At-Risk": "#FF8C00",
    "Hibernating": ACCENT_RED,
}


@st.cache_data
def generate_funnel_data(seed: int = 42) -> pd.DataFrame:
    """Simulate the 'Noon Minutes' conversion funnel over the last 24 hours,
    with volume decaying as surge-fee friction increases at peak hours."""
    rng = np.random.default_rng(seed)
    hours = list(range(24))
    peak_hours = {12, 13, 18, 19, 20, 21}

    rows = []
    for h in hours:
        base_sessions = rng.integers(1400, 1900)
        surge_multiplier = 1.6 if h in peak_hours else 1.0
        sessions = int(base_sessions * (1.3 if h in peak_hours else 1.0))
        add_to_cart = int(sessions * rng.uniform(0.52, 0.62))
        # Surge friction disproportionately kills checkout conversion
        checkout_rate = rng.uniform(0.34, 0.44) / surge_multiplier if h in peak_hours else rng.uniform(0.55, 0.65)
        reached_checkout = int(add_to_cart * checkout_rate)
        purchase_rate = rng.uniform(0.45, 0.55) / (1.15 if h in peak_hours else 1.0)
        completed_purchase = int(reached_checkout * purchase_rate)
        rows.append({
            "hour": h,
            "is_peak": h in peak_hours,
            "Sessions": sessions,
            "Add to Cart": add_to_cart,
            "Reached Checkout": reached_checkout,
            "Completed Purchase": completed_purchase,
        })
    return pd.DataFrame(rows)


@st.cache_data
def generate_neighborhood_demand(seed: int = 7) -> pd.DataFrame:
    """Simulate order velocity per neighborhood dark store with a micro-seasonal
    spike embedded in 2-3 neighborhoods, invisible at the city-average level."""
    rng = np.random.default_rng(seed)
    rows = []
    spike_zones = {"Al Barsha", "Muwaileh"}
    for n in NEIGHBORHOODS:
        base_velocity = rng.integers(40, 90)
        spike_boost = rng.integers(70, 130) if n["name"] in spike_zones else 0
        current_stock = rng.integers(150, 400)
        orders_last_24h = base_velocity + spike_boost + rng.integers(-5, 5)
        stockout_risk = np.clip((orders_last_24h * 3 - current_stock) / (current_stock + 1), -1, 2)
        rows.append({
            "neighborhood": n["name"],
            "city": n["city"],
            "lat": n["lat"],
            "lon": n["lon"],
            "orders_last_24h": orders_last_24h,
            "current_dark_store_stock": current_stock,
            "stockout_risk_score": round(max(stockout_risk, 0) * 100, 1),
            "is_micro_spike_zone": n["name"] in spike_zones,
        })
    return pd.DataFrame(rows)


@st.cache_data
def generate_allocation_forecast(seed: int = 11) -> pd.DataFrame:
    """Compare a naive city-wide average allocation model against a hyper-local
    segmented demand forecast for one representative dark store over 14 days."""
    rng = np.random.default_rng(seed)
    days = pd.date_range(end=datetime.today(), periods=14).date
    actual_demand = []
    trend = 60
    for i in range(14):
        # Micro-seasonal spike in the back half (e.g., a local event / weather)
        spike = 45 if 8 <= i <= 11 else 0
        trend += rng.integers(-3, 5)
        actual_demand.append(max(trend + spike + rng.integers(-6, 6), 10))

    city_avg_allocation = [round(np.mean(actual_demand) + rng.integers(-4, 4)) for _ in range(14)]
    hyperlocal_forecast = [round(d * rng.uniform(0.93, 1.05)) for d in actual_demand]

    return pd.DataFrame({
        "date": days,
        "Actual Demand (Units)": actual_demand,
        "Broad City-Average Allocation": city_avg_allocation,
        "Hyper-Local Segmented Forecast": hyperlocal_forecast,
    })


@st.cache_data
def generate_customer_base(n_customers: int = 2500, seed: int = 99) -> pd.DataFrame:
    """Simulate a noon.com customer base with Recency, Frequency, Monetary value,
    predicted LTV, and churn probability, then assign RFM segments."""
    rng = np.random.default_rng(seed)

    recency_days = rng.exponential(scale=45, size=n_customers).astype(int)
    recency_days = np.clip(recency_days, 0, 365)

    frequency = rng.poisson(lam=6, size=n_customers) + 1
    monetary_aed = rng.gamma(shape=2.2, scale=180, size=n_customers) + 50

    df = pd.DataFrame({
        "customer_id": [f"NOON-{100000 + i}" for i in range(n_customers)],
        "recency_days": recency_days,
        "frequency": frequency,
        "monetary_aed": np.round(monetary_aed, 2),
    })

    # RFM scoring (1-5, 5 = best) via quantiles
    df["R_score"] = pd.qcut(df["recency_days"], 5, labels=[5, 4, 3, 2, 1]).astype(int)
    df["F_score"] = pd.qcut(df["frequency"].rank(method="first"), 5, labels=[1, 2, 3, 4, 5]).astype(int)
    df["M_score"] = pd.qcut(df["monetary_aed"], 5, labels=[1, 2, 3, 4, 5]).astype(int)
    df["RFM_score"] = df["R_score"].astype(str) + df["F_score"].astype(str) + df["M_score"].astype(str)

    def assign_segment(row):
        r, f, m = row["R_score"], row["F_score"], row["M_score"]
        avg = (f + m) / 2
        if r >= 4 and avg >= 4:
            return "Champions"
        elif r >= 3 and avg >= 3:
            return "Loyal Customers"
        elif r >= 3 and avg < 3:
            return "Promising"
        elif r <= 2 and avg >= 3:
            return "At-Risk"
        else:
            return "Hibernating"

    df["segment"] = df.apply(assign_segment, axis=1)

    # Predicted LTV: driven by frequency & monetary, dampened by recency decay
    recency_decay = np.exp(-df["recency_days"] / 180)
    df["predicted_ltv_aed"] = np.round(
        df["monetary_aed"] * df["frequency"] * 0.6 * recency_decay + rng.normal(0, 50, n_customers), 2
    )
    df["predicted_ltv_aed"] = df["predicted_ltv_aed"].clip(lower=20)

    # Churn probability: higher recency & lower frequency -> higher churn risk
    raw_churn = (df["recency_days"] / 365) * 0.7 - (df["frequency"] / df["frequency"].max()) * 0.4
    df["churn_probability"] = np.round(
        1 / (1 + np.exp(-6 * (raw_churn - raw_churn.mean()) / raw_churn.std())), 3
    )

    return df


# ==============================================================================
# 2. SIDEBAR — GLOBAL NAVIGATION & FILTERS
# ==============================================================================

with st.sidebar:
    st.markdown("## 🟡 noon.com")
    st.caption("SBR — Customer Segmentation for Organisation Growth")
    st.markdown("---")
    st.markdown("### North Star Metric")
    st.metric("Weekly Active Repeat Buyers", "412,880", "+3.4% WoW")
    st.markdown("---")
    st.markdown("### Global Filters")
    region_filter = st.multiselect(
        "Region",
        options=sorted({n["city"] for n in NEIGHBORHOODS}),
        default=sorted({n["city"] for n in NEIGHBORHOODS}),
    )
    date_range = st.date_input(
        "Analysis Window",
        value=(datetime.today() - timedelta(days=30), datetime.today()),
    )
    st.markdown("---")
    st.markdown("### Framework Reference")
    st.info(
        "Grounded in the *Data-Driven Growth with Python* framework: "
        "North Star Metrics, RFM Segmentation, LTV Prediction, Churn Modeling "
        "and Cohort Analysis — applied to three live noon.com business problems."
    )
    st.markdown("---")
    st.caption("Academic prototype · Synthetic data · Not affiliated with noon.com")

# ==============================================================================
# 3. HERO BANNER
# ==============================================================================

st.markdown(
    """
    <div class="hero-banner">
        <h1>Customer Segmentation for Organisation Growth</h1>
        <p>A decision-support dashboard applying RFM, LTV, Churn & Cohort analytics to noon.com's growth challenges</p>
    </div>
    """,
    unsafe_allow_html=True,
)

kpi1, kpi2, kpi3, kpi4 = st.columns(4)
kpi1.metric("Cart Abandonment (Peak Hrs)", "58.2%", "-4.1 pts target", delta_color="inverse")
kpi2.metric("Dark Store Stockout Incidents", "27 / month", "-12 vs. legacy model", delta_color="inverse")
kpi3.metric("Avg. Predicted Customer LTV", "AED 1,284", "+9.6% YoY")
kpi4.metric("Blended Churn Probability", "18.7%", "+2.2 pts risk", delta_color="inverse")

st.markdown("")

# ==============================================================================
# 4. TABS
# ==============================================================================

tab1, tab2, tab3 = st.tabs([
    "🛒 Noon Minutes Funnel & Dynamic Pricing",
    "📍 Hyper-Local Segmentation & Dark Stores",
    "💰 Predictive LTV & Margin-Optimized Promotions",
])

# ------------------------------------------------------------------------------
# TAB 1 — NOON MINUTES FUNNEL & DYNAMIC PRICING
# ------------------------------------------------------------------------------
with tab1:
    st.markdown(
        """
        <div class="problem-card">
            <h4>Problem 1 — High Cart Abandonment in Noon Minutes</h4>
            Uncontextualized dynamic delivery fees and surge pricing at peak hours cause impulse
            grocery baskets to be abandoned right before checkout, eroding conversion during noon.com's
            highest-intent windows.
        </div>
        """,
        unsafe_allow_html=True,
    )

    funnel_df = generate_funnel_data()

    col_left, col_right = st.columns([1, 1])

    with col_left:
        st.subheader("24-Hour Conversion Funnel")
        hour_mode = st.radio(
            "View funnel for:",
            ["All Day (Aggregated)", "Peak Hours Only", "Off-Peak Hours Only"],
            horizontal=True,
        )
        if hour_mode == "Peak Hours Only":
            subset = funnel_df[funnel_df["is_peak"]]
        elif hour_mode == "Off-Peak Hours Only":
            subset = funnel_df[~funnel_df["is_peak"]]
        else:
            subset = funnel_df

        stage_totals = subset[["Sessions", "Add to Cart", "Reached Checkout", "Completed Purchase"]].sum()

        fig_funnel = go.Figure(
            go.Funnel(
                y=list(stage_totals.index),
                x=list(stage_totals.values),
                textposition="inside",
                textinfo="value+percent initial",
                marker={"color": [NOON_BLACK, NOON_GREY, "#F9A825", NOON_YELLOW]},
                connector={"line": {"color": NOON_LIGHT_GREY, "width": 2}},
            )
        )
        fig_funnel.update_layout(
            template=PLOTLY_TEMPLATE,
            height=430,
            margin=dict(t=20, b=20, l=10, r=10),
        )
        st.plotly_chart(fig_funnel, use_container_width=True)

        checkout_rate = stage_totals["Completed Purchase"] / stage_totals["Sessions"] * 100
        st.caption(f"End-to-end conversion for selected window: **{checkout_rate:.1f}%**")

    with col_right:
        st.subheader("Cart-to-Checkout Drop by Hour")
        funnel_df["checkout_drop_rate"] = 1 - (funnel_df["Reached Checkout"] / funnel_df["Add to Cart"])
        fig_hourly = px.bar(
            funnel_df,
            x="hour",
            y="checkout_drop_rate",
            color="is_peak",
            color_discrete_map={True: ACCENT_RED, False: NOON_YELLOW},
            labels={"hour": "Hour of Day", "checkout_drop_rate": "Cart → Checkout Drop Rate", "is_peak": "Peak Hour"},
        )
        fig_hourly.update_layout(
            template=PLOTLY_TEMPLATE,
            height=430,
            yaxis_tickformat=".0%",
            margin=dict(t=20, b=20, l=10, r=10),
        )
        st.plotly_chart(fig_hourly, use_container_width=True)
        st.caption("Red bars mark peak-demand hours where surge delivery fees drive the sharpest drop-off.")

    st.markdown("---")
    st.subheader("💡 Solution Simulator — Contextual Surge-Fee Waiver")
    st.write(
        "Instead of a flat surge fee, noon.com nudges the customer toward a small basket top-up "
        "that waives the fee entirely — converting an abandoned cart into a completed, higher-margin order."
    )

    sim_col1, sim_col2 = st.columns([1, 1.4])

    with sim_col1:
        current_basket = st.slider("Current basket value (AED)", 10, 200, 62, step=1)
        surge_fee = st.slider("Applicable surge fee (AED)", 3, 25, 12, step=1)
        waiver_threshold = st.slider("Waiver threshold — spend above (AED)", 50, 250, 80, step=5)
        is_peak_toggle = st.toggle("Simulate during peak hour", value=True)

    with sim_col2:
        effective_fee = surge_fee if is_peak_toggle else max(surge_fee * 0.3, 0)
        remaining = max(waiver_threshold - current_basket, 0)
        progress_pct = min(current_basket / waiver_threshold, 1.0)

        st.markdown(f"#### Delivery Fee Status: {'🟠 Surge Active' if is_peak_toggle else '🟢 Standard'}")
        st.progress(progress_pct)

        if remaining > 0:
            st.warning(
                f"Add **AED {remaining:.0f} more** to your basket to **waive the AED {effective_fee:.0f} surge fee** "
                f"and unlock free-of-surge Noon Minutes delivery."
            )
        else:
            st.success(
                f"🎉 Basket qualifies! Surge fee of **AED {effective_fee:.0f} waived** — "
                f"estimated total savings passed to customer while increasing basket size."
            )

        uplift_aed = min(remaining, 30) if remaining > 0 else 0
        st.metric(
            "Simulated Basket Uplift vs. Flat Surge Fee",
            f"AED {current_basket + uplift_aed:.0f}",
            f"+AED {uplift_aed:.0f} incremental" if uplift_aed > 0 else "Fee waived, order salvaged",
        )
        st.caption(
            "By reframing the fee as a reachable incentive rather than a fixed penalty, noon.com converts "
            "price-sensitive drop-off into incremental basket value instead of losing the order outright."
        )

# ------------------------------------------------------------------------------
# TAB 2 — HYPER-LOCAL SEGMENTATION & DARK STORE INVENTORY
# ------------------------------------------------------------------------------
with tab2:
    st.markdown(
        """
        <div class="problem-card">
            <h4>Problem 2 — Dark Store Stock-Outs from City-Wide Averaging</h4>
            Inventory is allocated using broad city-level averages, masking neighborhood-level micro-seasonal
            demand spikes and causing stock-outs exactly where hyper-local clusters of customers need product most.
        </div>
        """,
        unsafe_allow_html=True,
    )

    demand_df = generate_neighborhood_demand()
    if region_filter:
        demand_df = demand_df[demand_df["city"].isin(region_filter)]

    map_col, table_col = st.columns([1.4, 1])

    with map_col:
        st.subheader("Order Velocity by Neighborhood (Dark Store Grid)")
        fig_map = px.scatter_mapbox(
            demand_df,
            lat="lat",
            lon="lon",
            size="orders_last_24h",
            color="stockout_risk_score",
            color_continuous_scale=["#2ECC71", NOON_YELLOW, ACCENT_RED],
            size_max=38,
            zoom=8.2,
            hover_name="neighborhood",
            hover_data={
                "lat": False, "lon": False,
                "orders_last_24h": True,
                "current_dark_store_stock": True,
                "stockout_risk_score": True,
            },
            mapbox_style="carto-positron",
        )
        fig_map.update_layout(
            height=460,
            margin=dict(t=10, b=0, l=0, r=0),
            coloraxis_colorbar=dict(title="Stock-out Risk"),
        )
        st.plotly_chart(fig_map, use_container_width=True)
        st.caption(
            "Bubble size = order volume (last 24h). Color = stock-out risk score. "
            "Spike zones (e.g., Al Barsha, Muwaileh) show high risk invisible at the city-average level."
        )

    with table_col:
        st.subheader("Micro-Spike Watchlist")
        watch_df = demand_df.sort_values("stockout_risk_score", ascending=False)[
            ["neighborhood", "city", "orders_last_24h", "current_dark_store_stock", "stockout_risk_score"]
        ]
        st.dataframe(
            watch_df,
            use_container_width=True,
            height=460,
            hide_index=True,
            column_config={
                "neighborhood": st.column_config.TextColumn("Neighborhood"),
                "city": st.column_config.TextColumn("City"),
                "orders_last_24h": st.column_config.NumberColumn("Orders (24h)"),
                "current_dark_store_stock": st.column_config.NumberColumn("Current Stock"),
                "stockout_risk_score": st.column_config.ProgressColumn(
                    "Stock-out Risk",
                    min_value=0,
                    max_value=float(max(watch_df["stockout_risk_score"].max(), 1)),
                    format="%.1f",
                ),
            },
        )

    st.markdown("---")
    st.subheader("Broad City-Average vs. Hyper-Local Segmented Forecasting")

    forecast_df = generate_allocation_forecast()
    fig_forecast = go.Figure()
    fig_forecast.add_trace(go.Scatter(
        x=forecast_df["date"], y=forecast_df["Actual Demand (Units)"],
        mode="lines+markers", name="Actual Demand",
        line=dict(color=NOON_BLACK, width=3),
    ))
    fig_forecast.add_trace(go.Scatter(
        x=forecast_df["date"], y=forecast_df["Broad City-Average Allocation"],
        mode="lines+markers", name="Broad City-Average Allocation",
        line=dict(color=ACCENT_RED, width=2, dash="dash"),
    ))
    fig_forecast.add_trace(go.Scatter(
        x=forecast_df["date"], y=forecast_df["Hyper-Local Segmented Forecast"],
        mode="lines+markers", name="Hyper-Local Segmented Forecast",
        line=dict(color=NOON_YELLOW, width=3),
    ))
    fig_forecast.update_layout(
        template=PLOTLY_TEMPLATE,
        height=430,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        margin=dict(t=40, b=20, l=10, r=10),
        yaxis_title="Units Demanded",
        xaxis_title="Date",
    )
    st.plotly_chart(fig_forecast, use_container_width=True)

    gap_city = np.abs(forecast_df["Actual Demand (Units)"] - forecast_df["Broad City-Average Allocation"]).mean()
    gap_local = np.abs(forecast_df["Actual Demand (Units)"] - forecast_df["Hyper-Local Segmented Forecast"]).mean()
    fc1, fc2, fc3 = st.columns(3)
    fc1.metric("Avg. Forecast Error — City Average", f"{gap_city:.1f} units")
    fc2.metric("Avg. Forecast Error — Hyper-Local", f"{gap_local:.1f} units")
    fc3.metric("Accuracy Improvement", f"{(1 - gap_local / gap_city) * 100:.0f}% lower error")
    st.caption(
        "Hyper-local segmented forecasting tracks the actual micro-seasonal spike (mid-window) far more "
        "closely than a flat city-wide average, enabling automated, cluster-level replenishment triggers "
        "instead of reactive restocking after a stock-out has already occurred."
    )

# ------------------------------------------------------------------------------
# TAB 3 — PREDICTIVE LTV & MARGIN-OPTIMIZED PROMOTIONS
# ------------------------------------------------------------------------------
with tab3:
    st.markdown(
        """
        <div class="problem-card">
            <h4>Problem 3 — Margin Erosion from Blanket Promotions</h4>
            Flat 20% discount codes are sent uniformly to loyal "Champions" who would have purchased anyway,
            while "At-Risk" customers vulnerable to churning to competitors receive no differentiated incentive.
        </div>
        """,
        unsafe_allow_html=True,
    )

    customers_df = generate_customer_base()

    seg_col, dist_col = st.columns([1, 1])

    with seg_col:
        st.subheader("RFM Segmentation Matrix")
        rfm_pivot = customers_df.pivot_table(
            index="F_score", columns="R_score", values="customer_id", aggfunc="count", fill_value=0
        ).sort_index(ascending=False)
        fig_heat = px.imshow(
            rfm_pivot,
            labels=dict(x="Recency Score (5 = most recent)", y="Frequency Score (5 = most frequent)", color="Customers"),
            color_continuous_scale=NOON_SEQUENTIAL,
            text_auto=True,
            aspect="auto",
        )
        fig_heat.update_layout(template=PLOTLY_TEMPLATE, height=400, margin=dict(t=20, b=20, l=10, r=10))
        st.plotly_chart(fig_heat, use_container_width=True)

        seg_counts = customers_df["segment"].value_counts().reindex(RFM_SEGMENT_ORDER)
        fig_seg_bar = px.bar(
            x=seg_counts.index, y=seg_counts.values,
            color=seg_counts.index,
            color_discrete_map=RFM_SEGMENT_COLORS,
            labels={"x": "Segment", "y": "Customer Count"},
        )
        fig_seg_bar.update_layout(template=PLOTLY_TEMPLATE, height=300, showlegend=False, margin=dict(t=10, b=10, l=10, r=10))
        st.plotly_chart(fig_seg_bar, use_container_width=True)

    with dist_col:
        st.subheader("Predicted LTV Distribution by Segment")
        fig_ltv = px.violin(
            customers_df, x="segment", y="predicted_ltv_aed", color="segment",
            color_discrete_map=RFM_SEGMENT_COLORS,
            category_orders={"segment": RFM_SEGMENT_ORDER},
            box=True, points=False,
        )
        fig_ltv.update_layout(template=PLOTLY_TEMPLATE, height=340, showlegend=False, margin=dict(t=20, b=10, l=10, r=10), yaxis_title="Predicted LTV (AED)")
        st.plotly_chart(fig_ltv, use_container_width=True)

        st.subheader("Churn Probability Curve by Segment")
        fig_churn = px.histogram(
            customers_df, x="churn_probability", color="segment",
            color_discrete_map=RFM_SEGMENT_COLORS,
            category_orders={"segment": RFM_SEGMENT_ORDER},
            nbins=30, opacity=0.75, barmode="overlay", histnorm="probability density",
        )
        fig_churn.update_layout(template=PLOTLY_TEMPLATE, height=340, margin=dict(t=20, b=10, l=10, r=10), xaxis_title="Churn Probability", yaxis_title="Density")
        st.plotly_chart(fig_churn, use_container_width=True)

    st.markdown("---")
    st.subheader("💰 Promotional ROI Calculator — Blanket vs. Predictive Targeting")

    roi_col1, roi_col2 = st.columns([1, 1.6])

    with roi_col1:
        promo_budget = st.number_input("Total promotional budget (AED)", min_value=5000, max_value=1000000, value=100000, step=5000)
        blanket_discount_pct = st.slider("Blanket discount rate (%)", 5, 30, 20)
        targeted_at_risk_discount_pct = st.slider("Targeted discount rate for At-Risk (%)", 10, 40, 25)
        avg_order_value = st.number_input("Average order value (AED)", min_value=20, max_value=2000, value=180, step=10)

    with roi_col2:
        n_customers = len(customers_df)
        seg_shares = customers_df["segment"].value_counts(normalize=True).reindex(RFM_SEGMENT_ORDER).fillna(0)

        # --- Blanket promotion: budget spread evenly, redeemed mostly by Champions/Loyal (who'd buy anyway) ---
        blanket_reach = n_customers
        blanket_redemption_rate = 0.62
        blanket_redeemers = int(blanket_reach * blanket_redemption_rate)
        blanket_incremental_rate = 0.12  # only 12% of redemptions are truly incremental (rest would've bought anyway)
        blanket_cost = blanket_redeemers * avg_order_value * (blanket_discount_pct / 100)
        blanket_incremental_revenue = blanket_redeemers * blanket_incremental_rate * avg_order_value
        blanket_roi = (blanket_incremental_revenue - blanket_cost) / blanket_cost * 100 if blanket_cost > 0 else 0

        # --- Predictive targeting: heavier discount only to At-Risk + light retention nudge to Promising ---
        at_risk_n = int(n_customers * seg_shares.get("At-Risk", 0))
        promising_n = int(n_customers * seg_shares.get("Promising", 0))
        champions_n = int(n_customers * seg_shares.get("Champions", 0))

        targeted_redemption_rate = 0.48
        at_risk_redeemers = int(at_risk_n * targeted_redemption_rate)
        promising_redeemers = int(promising_n * targeted_redemption_rate)

        targeted_cost = (
            at_risk_redeemers * avg_order_value * (targeted_at_risk_discount_pct / 100)
            + promising_redeemers * avg_order_value * 0.10
        )
        # At-risk incremental rate much higher since these customers were genuinely about to churn
        targeted_incremental_rate_at_risk = 0.55
        targeted_incremental_rate_promising = 0.30
        targeted_incremental_revenue = (
            at_risk_redeemers * targeted_incremental_rate_at_risk * avg_order_value
            + promising_redeemers * targeted_incremental_rate_promising * avg_order_value
        )
        # Champions get zero discount spend — pure margin preserved
        champions_preserved_margin = champions_n * avg_order_value * (blanket_discount_pct / 100) * blanket_redemption_rate
        targeted_roi = (
            (targeted_incremental_revenue - targeted_cost) / targeted_cost * 100 if targeted_cost > 0 else 0
        )

        # Scale both strategies to fit the user's stated budget for a fair comparison
        blanket_scale = promo_budget / blanket_cost if blanket_cost > 0 else 0
        targeted_scale = promo_budget / targeted_cost if targeted_cost > 0 else 0

        comparison_df = pd.DataFrame({
            "Strategy": ["Blanket Mass-Promotion", "Predictive Segment Targeting"],
            "Spend (AED)": [promo_budget, promo_budget],
            "Incremental Revenue (AED)": [
                blanket_incremental_revenue * blanket_scale,
                (targeted_incremental_revenue + champions_preserved_margin) * targeted_scale,
            ],
        })
        comparison_df["Net ROI (AED)"] = comparison_df["Incremental Revenue (AED)"] - comparison_df["Spend (AED)"]
        comparison_df["ROI %"] = (comparison_df["Net ROI (AED)"] / comparison_df["Spend (AED)"] * 100).round(1)

        fig_roi = px.bar(
            comparison_df, x="Strategy", y="Incremental Revenue (AED)",
            color="Strategy", color_discrete_map={
                "Blanket Mass-Promotion": ACCENT_RED,
                "Predictive Segment Targeting": NOON_YELLOW,
            },
            text=comparison_df["ROI %"].astype(str) + "% ROI",
        )
        fig_roi.add_hline(y=promo_budget, line_dash="dash", line_color=NOON_BLACK,
                           annotation_text="Budget Spent", annotation_position="top left")
        fig_roi.update_traces(textposition="outside")
        fig_roi.update_layout(template=PLOTLY_TEMPLATE, height=380, showlegend=False, margin=dict(t=40, b=20, l=10, r=10))
        st.plotly_chart(fig_roi, use_container_width=True)

        roi_m1, roi_m2, roi_m3 = st.columns(3)
        roi_m1.metric("Blanket ROI", f"{comparison_df.iloc[0]['ROI %']:.1f}%")
        roi_m2.metric("Predictive Targeting ROI", f"{comparison_df.iloc[1]['ROI %']:.1f}%")
        uplift = comparison_df.iloc[1]["ROI %"] - comparison_df.iloc[0]["ROI %"]
        roi_m3.metric("ROI Uplift from Targeting", f"+{uplift:.1f} pts")

        st.caption(
            "Predictive targeting reallocates the same budget away from Champions (who convert regardless) "
            "toward At-Risk customers with genuine churn exposure, converting discount spend from pure "
            "margin loss into defensive, retention-driving revenue."
        )

    st.markdown("---")
    with st.expander("📋 View Underlying Customer-Level RFM / LTV / Churn Data"):
        st.dataframe(
            customers_df[[
                "customer_id", "recency_days", "frequency", "monetary_aed",
                "RFM_score", "segment", "predicted_ltv_aed", "churn_probability",
            ]].sort_values("predicted_ltv_aed", ascending=False),
            use_container_width=True,
            height=350,
        )

# ==============================================================================
# FOOTER
# ==============================================================================
st.markdown("---")
st.caption(
    "SBR — Customer Segmentation for Organisation Growth · Synthetic data pipeline for academic demonstration "
    "purposes only · Not affiliated with or endorsed by noon.com · Methodology inspired by the "
    "'Data-Driven Growth with Python' framework (North Star Metrics, RFM, LTV, Churn, Cohort Analysis)."
)
