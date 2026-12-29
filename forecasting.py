import warnings
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error

from src.attention_model import lstm_attention_forecast

def _metrics(actual, predicted):
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    mae = mean_absolute_error(actual, predicted)
    rmse = np.sqrt(mean_squared_error(actual, predicted))
    nonzero = np.abs(actual) > 1e-8
    mape = np.mean(np.abs((actual[nonzero] - predicted[nonzero]) / actual[nonzero])) * 100
    return {"MAE": mae, "RMSE": rmse, "MAPE (%)": mape}

def run_all_models(series, test_weeks=52, horizon=12):
    from statsmodels.tsa.arima.model import ARIMA
    from statsmodels.tsa.statespace.sarimax import SARIMAX

    series = pd.Series(series).dropna().astype(float).sort_index()
    if len(series) <= test_weeks + 110:
        raise ValueError("Use more historical data or reduce the test period.")

    train = series.iloc[:-test_weeks]
    test = series.iloc[-test_weeks:]
    predictions = {}
    future = {}

    # ARIMA baseline model
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        arima = ARIMA(train, order=(2, 1, 2)).fit()
        predictions["ARIMA"] = pd.Series(
            arima.forecast(steps=len(test)).to_numpy(), index=test.index
        )
        arima_full = ARIMA(series, order=(2, 1, 2)).fit()
        future_index = pd.date_range(
            series.index[-1] + pd.offsets.Week(weekday=4),
            periods=horizon, freq="W-FRI"
        )
        future["ARIMA"] = pd.Series(
            arima_full.forecast(steps=horizon).to_numpy(), index=future_index
        )

    # Seasonal ARIMA: annual pattern in weekly observations (m=52).
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sarima = SARIMAX(
            train, order=(1, 1, 1), seasonal_order=(1, 0, 1, 52),
            enforce_stationarity=False, enforce_invertibility=False
        ).fit(disp=False, maxiter=150)
        predictions["SARIMA"] = pd.Series(
            sarima.forecast(steps=len(test)).to_numpy(), index=test.index
        )
        sarima_full = SARIMAX(
            series, order=(1, 1, 1), seasonal_order=(1, 0, 1, 52),
            enforce_stationarity=False, enforce_invertibility=False
        ).fit(disp=False, maxiter=150)
        future["SARIMA"] = pd.Series(
            sarima_full.forecast(steps=horizon).to_numpy(), index=future_index
        )

    # LSTM + Attention. If TensorFlow is unavailable, report a clear dependency error.
    lstm_test, lstm_future = lstm_attention_forecast(
        train.values, test.values, horizon=horizon, window=52
    )
    predictions["LSTM + Attention"] = pd.Series(lstm_test, index=test.index)
    future["LSTM + Attention"] = pd.Series(lstm_future, index=future_index)

    # Naive persistence benchmark.
    predictions["Persistence"] = pd.Series(
        np.repeat(train.iloc[-1], len(test)), index=test.index
    )
    future["Persistence"] = pd.Series(
        np.repeat(series.iloc[-1], horizon), index=future_index
    )

    metric_rows = []
    for name, pred in predictions.items():
        row = {"Model": name}
        row.update(_metrics(test.values, pred.values))
        metric_rows.append(row)
    metrics = pd.DataFrame(metric_rows).set_index("Model").sort_values("MAE")

    return {
        "actual": test,
        "test_predictions": predictions,
        "future_forecasts": future,
        "metrics": metrics,
    }
