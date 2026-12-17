import tensorflow as tf


def build_linear_regressor(input_dim: int, learning_rate: float = 1e-2) -> tf.keras.Model:
    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(input_dim,)),
        tf.keras.layers.Dense(1, activation="linear", name="linear_output"),
    ])
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss="mse",
        metrics=["mae"],
    )
    return model


def build_dnn_regressor(
    input_dim: int,
    hidden_units: tuple[int, ...] = (64, 32),
    dropout_rate: float = 0.1,
    learning_rate: float = 1e-3,
) -> tf.keras.Model:
    layers: list[tf.keras.layers.Layer] = [tf.keras.layers.Input(shape=(input_dim,))]
    for idx, units in enumerate(hidden_units):
        layers.append(tf.keras.layers.Dense(units, activation="relu", name=f"dnn_dense_{idx + 1}"))
        if dropout_rate > 0:
            layers.append(tf.keras.layers.Dropout(dropout_rate))
    layers.append(tf.keras.layers.Dense(1, activation="linear", name="dnn_output"))

    model = tf.keras.Sequential(layers)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss="mse",
        metrics=["mae"],
    )
    return model