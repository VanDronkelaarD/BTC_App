import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import requests
from streamlit_navigation_bar import st_navbar

# ------------------------------
# Fetch Binance Data (public API)
# ------------------------------
def get_binance_data(symbol="BTCUSDT", interval="1h", limit=1000):
    url = "https://api.binance.com/api/v3/klines"
    params = {"symbol": symbol, "interval": interval, "limit": limit}
    response = requests.get(url, params=params)
    data = response.json()

    df = pd.DataFrame(data, columns=[
        "timestamp", "open", "high", "low", "close", "volume", 
        "close_time", "quote_asset_volume", "number_of_trades",
        "taker_buy_base", "taker_buy_quote", "ignore"
    ])

    df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms")
    df["open"] = df["open"].astype(float)
    df["high"] = df["high"].astype(float)
    df["low"] = df["low"].astype(float)
    df["close"] = df["close"].astype(float)
    df["volume"] = df["volume"].astype(float)

    return df[["timestamp", "open", "high", "low", "close", "volume"]]

# ------------------------------
# Compute Pivot, Time & Distance Stats
# ------------------------------
def compute_stats(df):
    last_close = df["close"].iloc[-1]
    last_high = df["high"].max()
    last_low = df["low"].min()

    # Pivot point
    pivot = (last_high + last_low + last_close) / 3

    # Time since last high/low
    idx_last_high = df["high"].idxmax()
    idx_last_low = df["low"].idxmin()
    time_since_high = df["timestamp"].iloc[-1] - df["timestamp"].iloc[idx_last_high]
    time_since_low = df["timestamp"].iloc[-1] - df["timestamp"].iloc[idx_last_low]

    # Distance stats
    distance_high = (last_close - last_high) / last_high * 100
    distance_low = (last_close - last_low) / last_low * 100
    distance_pivot = (last_close - pivot) / pivot * 100

    return {
        "Last Close": last_close,
        "Last High": last_high,
        "Last Low": last_low,
        "Pivot": pivot,
        "Time Since High": str(time_since_high),
        "Time Since Low": str(time_since_low),
        "Distance from High (%)": round(distance_high, 2),
        "Distance from Low (%)": round(distance_low, 2),
        "Distance from Pivot (%)": round(distance_pivot, 2),
    }

# ------------------------------
# Confidence Target Calculation
# ------------------------------
def confidence_targets(df, threshold=1.0):
    """Percentage of candles that moved at least threshold% away from open."""
    moves = (df["high"] - df["open"]).abs() / df["open"] * 100
    percent_reached = (moves > threshold).mean() * 100
    return round(percent_reached, 1)

# ------------------------------
# Summary Comparison (2 timeframes)
# ------------------------------
def summary_view(df_short, df_long, tf_short, tf_long):
    stats_short = compute_stats(df_short)
    stats_long = compute_stats(df_long)

    conf_short = confidence_targets(df_short, 1.0)
    conf_long = confidence_targets(df_long, 1.0)

    summary = pd.DataFrame([
        {
            "Metric": "Risk of Flip",
            f"{tf_short}": "✅ Low Risk" if stats_short["Distance from Low (%)"] > -5 else "⚠️ Possible Risk",
            f"{tf_long}": "✅ Low Risk" if stats_long["Distance from Low (%)"] > -5 else "⚠️ Possible Risk",
        },
        {
            "Metric": "Trend Status",
            f"{tf_short}": "✅ Likely Holding" if stats_short["Distance from Pivot (%)"] > 0 else "❌ Weak",
            f"{tf_long}": "✅ Likely Holding" if stats_long["Distance from Pivot (%)"] > 0 else "❌ Weak",
        },
        {
            "Metric": "Confidence Target (1% move)",
            f"{tf_short}": f"{conf_short}% sessions moved >1%",
            f"{tf_long}": f"{conf_long}% sessions moved >1%",
        }
    ])
    return summary

# ------------------------------
# Compute pivot stats
# ------------------------------
def compute_pivot_stats(df, timeframe="weekly"):
    results = []

    if timeframe == "weekly":
        group_obj = df["timestamp"].dt.to_period("W")
    elif timeframe == "daily":
        group_obj = df["timestamp"].dt.to_period("D")
    elif timeframe == "monthly":
        group_obj = df["timestamp"].dt.to_period("M")
    else:
        raise ValueError("timeframe must be weekly, daily or monthly")

    # collect P1 and P2 per group
    for period, group in df.groupby(group_obj):
        high_time = group.loc[group["high"].idxmax(), "timestamp"]
        low_time  = group.loc[group["low"].idxmin(), "timestamp"]

        if low_time < high_time:
            P1, P2 = ("Low", low_time), ("High", high_time)
        else:
            P1, P2 = ("High", high_time), ("Low", low_time)

        results.append({"period": period.start_time, "P1": P1, "P2": P2})

    res_df = pd.DataFrame(results)

    # Dimension depending on timeframe
    if timeframe == "weekly":
        res_df["P1_dim"] = res_df["P1"].apply(lambda x: x[1].day_name())
        res_df["P2_dim"] = res_df["P2"].apply(lambda x: x[1].day_name())
        dimensions = ["Monday","Tuesday","Wednesday","Thursday","Friday","Saturday","Sunday"]

    elif timeframe == "daily":
        res_df["P1_dim"] = res_df["P1"].apply(lambda x: x[1].hour)
        res_df["P2_dim"] = res_df["P2"].apply(lambda x: x[1].hour)
        dimensions = list(range(24))  # 0–23 hours

    elif timeframe == "monthly":
        res_df["P1_dim"] = res_df["P1"].apply(lambda x: x[1].day)
        res_df["P2_dim"] = res_df["P2"].apply(lambda x: x[1].day)
        dimensions = list(range(1,32))  # day of month

    # Percentages
    p1_counts = res_df["P1_dim"].value_counts(normalize=True) * 100
    p2_counts = res_df["P2_dim"].value_counts(normalize=True) * 100

    # "Last seen" counts
    last_p1, last_p2 = {}, {}
    for dim in dimensions:
        p1_occ = res_df[res_df["P1_dim"] == dim]
        p2_occ = res_df[res_df["P2_dim"] == dim]

        last_p1[dim] = (len(res_df) - p1_occ.index[-1]) if not p1_occ.empty else np.nan
        last_p2[dim] = (len(res_df) - p2_occ.index[-1]) if not p2_occ.empty else np.nan

    # Build table
    table = pd.DataFrame({
        "P1 %": [p1_counts.get(dim,0) for dim in dimensions],
        "Last P1": [last_p1[dim] for dim in dimensions],
        "P2 %": [p2_counts.get(dim,0) for dim in dimensions],
        "Last P2": [last_p2[dim] for dim in dimensions],
    }, index=dimensions)

    return table.round(1)


# -----------------------------
# 5. Streamlit App
# -----------------------------
st.set_page_config(page_title="BTC/USDT Dashboard", layout="wide")


from streamlit_option_menu import option_menu
with st.sidebar:
    page = option_menu(
        menu_title=None,
        options=["📈 Charts & Stats", "📌 Summary View", "⏰ Time Stats"]
    )

# -----------------------------
# Page 1: Charts & Stats
# -----------------------------
if page == "📈 Charts & Stats":
    # Sidebar Settings
    st.sidebar.header("⚙️ Settings")
    timeframes = ["15m", "1h", "4h", "1d", "1w", "1M"]  # Binance intervals
    tf_short = st.sidebar.selectbox("Select Shorter Timeframe", timeframes, index=1)
    tf_long = st.sidebar.selectbox("Select Longer Timeframe", timeframes, index=3)

    # Shared data fetch
    df_short = get_binance_data("BTCUSDT", tf_short, 500)
    df_long = get_binance_data("BTCUSDT", tf_long, 500)

    st.title("📊 BTC/USDT Trading Insights")

    # Chart short
    st.subheader(f"Price Chart ({tf_short})")
    fig = px.line(df_short, x="timestamp", y="close", title=f"BTC/USDT {tf_short} Close Price")
    st.plotly_chart(fig, use_container_width=True)

    # Stats
    st.subheader(f"Statistics ({tf_short})")
    st.write(compute_stats(df_short))

    st.subheader(f"Statistics ({tf_long})")
    st.write(compute_stats(df_long))

# -----------------------------
# Page 2: Summary View
# -----------------------------
elif page == "📌 Summary View":
    # Sidebar Settings
    st.sidebar.header("⚙️ Settings")
    timeframes = ["15m", "1h", "4h", "1d", "1w", "1M"]  # Binance intervals
    tf_short = st.sidebar.selectbox("Select Shorter Timeframe", timeframes, index=1)
    tf_long = st.sidebar.selectbox("Select Longer Timeframe", timeframes, index=3)

    # Shared data fetch
    df_short = get_binance_data("BTCUSDT", tf_short, 500)
    df_long = get_binance_data("BTCUSDT", tf_long, 500)
    
    st.title("📌 Summary View")
    st.dataframe(summary_view(df_short, df_long, tf_short, tf_long))

# -----------------------------
# Page 3: Time Stats
# -----------------------------
elif page == "⏰ Time Stats":
    st.title("⏰ P1 / P2 Occurrence Statistics")

    timeframe = st.selectbox("Select timeframe:", ["weekly", "daily", "monthly"])
    df_daily = get_binance_data("BTCUSDT", "1d", 1000)  # for stats

    stats = compute_pivot_stats(df_daily, timeframe=timeframe)

    # Format labels
    if timeframe == "daily":
        stats.index = [f"{h:02d}:00" for h in stats.index]
    elif timeframe == "weekly":
        stats.index = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    elif timeframe == "monthly":
        stats.index = [f"Day {d}" for d in stats.index]

    # Table
    st.subheader("Table View")
    st.dataframe(
        stats.style.background_gradient(cmap="Blues", axis=0)
                   .format({"P1 %": "{:.1f}%", "P2 %": "{:.1f}%"})
    )

    # Heatmap
    st.subheader("Heatmap View")
    heatmap_data = stats.reset_index().melt(id_vars="index", value_vars=["P1 %", "P2 %"])
    fig = px.imshow(
        heatmap_data.pivot(index="variable", columns="index", values="value"),
        color_continuous_scale="Blues",
        aspect="auto"
    )
    fig.update_layout(xaxis_title=timeframe.capitalize(), yaxis_title="Pivot Type")
    st.plotly_chart(fig, use_container_width=True)