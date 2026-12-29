import os
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
from sklearn.preprocessing import MinMaxScaler

def _build_model(window):
    import tensorflow as tf
    from tensorflow.keras import layers, Model

    inputs = layers.Input(shape=(window, 1))
    seq = layers.LSTM(32, return_sequences=True)(inputs)
    scores = layers.Dense(1, activation="tanh")(seq)
    weights = layers.Softmax(axis=1, name="attention_weights")(scores)
    context = layers.Multiply()([seq, weights])
    context = layers.Lambda(lambda x: tf.reduce_sum(x, axis=1))(context)
    x = layers.Dense(16, activation="relu")(context)
    output = layers.Dense(1)(x)
    model = Model(inputs, output)
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=0.001), loss="mse")
    return model

def lstm_attention_forecast(train, test, horizon, window=52, epochs=35):
    """
    Univariate LSTM + temporal attention.
    Scaler is fit on training observations only. Recursive forecasts are returned
    on the original price scale.
    """
    import tensorflow as tf
    tf.keras.utils.set_random_seed(42)

    train = np.asarray(train, dtype="float32")
    test = np.asarray(test, dtype="float32")
    if len(train) <= window + 10:
        raise ValueError("Not enough training observations for the LSTM window.")

    scaler = MinMaxScaler()
    train_scaled = scaler.fit_transform(train.reshape(-1, 1)).flatten()

    X, y = [], []
    for i in range(window, len(train_scaled)):
        X.append(train_scaled[i-window:i])
        y.append(train_scaled[i])
    X = np.asarray(X, dtype="float32").reshape(-1, window, 1)
    y = np.asarray(y, dtype="float32")

    model = _build_model(window)
    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="loss", patience=6, restore_best_weights=True
        )
    ]
    model.fit(X, y, epochs=epochs, batch_size=32, verbose=0, callbacks=callbacks)

    # One-step rolling test predictions: actual prior observations are available.
    history = list(train_scaled)
    test_preds_scaled = []
    for actual in test:
        x = np.asarray(history[-window:], dtype="float32").reshape(1, window, 1)
        pred = float(model.predict(x, verbose=0)[0, 0])
        test_preds_scaled.append(pred)
        history.append(float(scaler.transform([[actual]])[0, 0]))

    test_preds = scaler.inverse_transform(np.asarray(test_preds_scaled).reshape(-1, 1)).flatten()

    # Recursive future forecast.
    history = list(train_scaled) + list(
        scaler.transform(test.reshape(-1, 1)).flatten()
    )
    future_scaled = []
    for _ in range(horizon):
        x = np.asarray(history[-window:], dtype="float32").reshape(1, window, 1)
        pred = float(model.predict(x, verbose=0)[0, 0])
        future_scaled.append(pred)
        history.append(pred)
    future = scaler.inverse_transform(np.asarray(future_scaled).reshape(-1, 1)).flatten()
    return test_preds, future
