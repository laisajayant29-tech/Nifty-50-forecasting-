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

def _walk_forward(fitted, series, n_train):
    # Parameters stay as fitted on the training data. Each test week is
    # predicted using only the actual values before it (one step ahead).
    applied = fitted.apply(series.values)
    return np.asarray(applied.predict(start=n_train, end=len(series) - 1))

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
    future_index = pd.date_range(
        series.index[-1] + pd.offsets.Week(weekday=4),
        periods=horizon, freq="W-FRI"
    )
    sarima_args = dict(
        order=(1, 1, 1), seasonal_order=(1, 0, 1, 52),
        enforce_stationarity=False, enforce_invertibility=False
    )

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")

        # ARIMA
        arima = ARIMA(train.values, order=(2, 1, 2)).fit()
        predictions["ARIMA"] = pd.Series(
            _walk_forward(arima, series, len(train)), index=test.index
        )
        arima_full = ARIMA(series.values, order=(2, 1, 2)).fit()
        future["ARIMA"] = pd.Series(
            np.asarray(arima_full.forecast(steps=horizon)), index=future_index
        )

        # SARIMA (52-week seasonal period)
        sarima = SARIMAX(train.values, **sarima_args).fit(disp=False, maxiter=150)
        predictions["SARIMA"] = pd.Series(
            _walk_forward(sarima, series, len(train)), index=test.index
        )
        sarima_full = SARIMAX(series.values, **sarima_args).fit(disp=False, maxiter=150)
        future["SARIMA"] = pd.Series(
            np.asarray(sarima_full.forecast(steps=horizon)), index=future_index
        )

    # LSTM + Attention (logic lives in attention_model.py)
    lstm_test, lstm_future = lstm_attention_forecast(
        train.values, test.values, horizon=horizon, window=52
    )
    predictions["LSTM + Attention"] = pd.Series(lstm_test, index=test.index)
    future["LSTM + Attention"] = pd.Series(lstm_future, index=future_index)

    # Persistence: next week equals this week.
    predictions["Persistence"] = series.shift(1).iloc[-test_weeks:]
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
