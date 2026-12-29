import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from pathlib import Path

from src.data_utils import load_or_download_data, prepare_weekly_series
from src.forecasting import run_all_models

st.set_page_config(page_title="NIFTY 50 Forecast Lab", page_icon="📈", layout="wide")

st.title("📈 NIFTY 50 Time-Series Forecasting Lab")
st.caption("A comparative forecasting project using ARIMA, SARIMA and LSTM with Attention.")
st.info(
    "Educational research project only. Forecasts are experimental model outputs, "
    "not investment advice or guaranteed future prices."
)

with st.sidebar:
    st.header("Dataset settings")
    ticker = st.text_input("Yahoo Finance ticker", value="^NSEI")
    start_date = st.date_input("Start date", value=pd.Timestamp("2015-01-01"))
    horizon = st.slider("Forecast horizon (weeks)", min_value=4, max_value=52, value=12, step=4)
    test_weeks = st.slider("Test period (weeks)", min_value=26, max_value=104, value=52, step=13)
    st.caption("The project resamples daily observations to weekly closing prices.")

@st.cache_data(ttl=3600, show_spinner=False)
def get_data(symbol, start):
    return load_or_download_data(symbol, str(start))

try:
    with st.spinner("Loading historical market data..."):
        daily = get_data(ticker, start_date)
    weekly = prepare_weekly_series(daily)
except Exception as exc:
    st.error(f"Could not load market data: {exc}")
    st.stop()

if len(weekly) < max(160, test_weeks + 80):
    st.warning(
        f"Only {len(weekly)} weekly observations are available. "
        "Use a longer date range for a more meaningful comparison."
    )

latest = float(weekly.iloc[-1])
col1, col2, col3, col4 = st.columns(4)
col1.metric("Latest weekly close", f"{latest:,.2f}")
col2.metric("Weekly observations", f"{len(weekly):,}")
col3.metric("First observation", weekly.index.min().strftime("%d %b %Y"))
col4.metric("Latest observation", weekly.index.max().strftime("%d %b %Y"))

st.subheader("Historical NIFTY 50 closing values")
hist = go.Figure()
hist.add_trace(go.Scatter(x=weekly.index, y=weekly.values, mode="lines", name="Weekly close"))
hist.update_layout(height=390, xaxis_title="Date", yaxis_title="Index level", hovermode="x unified")
st.plotly_chart(hist, use_container_width=True)

with st.expander("View dataset", expanded=False):
    st.dataframe(weekly.rename("Close").to_frame(), use_container_width=True)
    st.download_button(
        "Download weekly dataset CSV",
        weekly.rename("Close").to_csv().encode("utf-8"),
        file_name="nifty50_weekly.csv",
        mime="text/csv",
    )

st.subheader("Train and compare forecasting models")
st.write(
    "The final observations are held out chronologically for testing. "
    "All models are evaluated against the same test period."
)
run = st.button("🚀 Run model comparison", type="primary", use_container_width=False)

if run:
    with st.spinner("Fitting ARIMA, SARIMA and LSTM with Attention. This can take a few minutes..."):
        try:
            results = run_all_models(weekly, test_weeks=test_weeks, horizon=horizon)
            st.session_state["forecast_results"] = results
        except Exception as exc:
            st.exception(exc)

if "forecast_results" in st.session_state:
    results = st.session_state["forecast_results"]
    metrics = results["metrics"]
    st.subheader("Model performance on the held-out test set")
    st.caption("Lower MAE, RMSE and MAPE generally indicate smaller forecast errors.")
    st.dataframe(metrics.style.format({
        "MAE": "{:,.2f}", "RMSE": "{:,.2f}", "MAPE (%)": "{:.2f}"
    }), use_container_width=True)

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=results["actual"].index, y=results["actual"].values,
                             mode="lines", name="Actual", line=dict(width=3)))
    for name, series in results["test_predictions"].items():
        fig.add_trace(go.Scatter(x=series.index, y=series.values, mode="lines", name=name))
    fig.update_layout(height=480, title="Actual vs predicted values (test period)",
                      xaxis_title="Date", yaxis_title="NIFTY 50 weekly close",
                      hovermode="x unified")
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Future forecast")
    ffig = go.Figure()
    ffig.add_trace(go.Scatter(x=weekly.tail(104).index, y=weekly.tail(104).values,
                              mode="lines", name="Recent actual"))
    for name, series in results["future_forecasts"].items():
        ffig.add_trace(go.Scatter(x=series.index, y=series.values, mode="lines+markers", name=name))
    ffig.update_layout(height=450, title=f"Next {horizon} weeks: model forecasts",
                       xaxis_title="Date", yaxis_title="Index level", hovermode="x unified")
    st.plotly_chart(ffig, use_container_width=True)

    st.subheader("Forecast values")
    forecast_table = pd.DataFrame(results["future_forecasts"])
    st.dataframe(forecast_table.style.format("{:,.2f}"), use_container_width=True)
    st.download_button(
        "Download forecast CSV",
        forecast_table.to_csv().encode("utf-8"),
        file_name="nifty50_forecasts.csv",
        mime="text/csv",
    )

    st.subheader("Model notes")
    st.markdown("""
    - **ARIMA** models non-seasonal temporal dependence after differencing.
    - **SARIMA** adds a seasonal component. This project uses a 52-week seasonal period
      as an approximate annual cycle in weekly observations.
    - **LSTM + Attention** learns sequence patterns and assigns learned weights to
      time steps in its input window.
    - **Persistence baseline** predicts that the next value will equal the latest known
      value. It is included as a simple benchmark.

    A lower score on one historical test period does not prove a model will perform
    better in the future. Results depend on the chosen period and market regime.
    """)
