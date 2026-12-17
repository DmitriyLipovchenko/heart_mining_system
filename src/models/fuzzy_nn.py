import numpy as np
import tensorflow as tf


class FuzzyLayer(tf.keras.layers.Layer):
    def __init__(self, output_dim: int, initial_centers=None, initial_sigmas=None, **kwargs):
        super().__init__(**kwargs)
        self.output_dim = int(output_dim)
        self.initial_centers = initial_centers
        self.initial_sigmas = initial_sigmas

    def build(self, input_shape):
        in_features = int(input_shape[-1])

        if self.initial_centers is None:
            c_init = tf.random_uniform_initializer(-1.5, 1.5)(
                shape=(in_features, self.output_dim), dtype=tf.float32
            )
        else:
            c_init = tf.convert_to_tensor(self.initial_centers, dtype=tf.float32)

        if self.initial_sigmas is None:
            a_init = tf.ones_initializer()(
                shape=(in_features, self.output_dim), dtype=tf.float32
            )
        else:
            a_init = tf.convert_to_tensor(self.initial_sigmas, dtype=tf.float32)

        self.centers = self.add_weight(
            name="fuzzy_centers",
            shape=(in_features, self.output_dim),
            initializer=tf.constant_initializer(c_init.numpy()),
            trainable=True,
        )
        self.sigmas = self.add_weight(
            name="fuzzy_sigmas",
            shape=(in_features, self.output_dim),
            initializer=tf.constant_initializer(a_init.numpy()),
            trainable=True,
        )
        super().build(input_shape)

    def call(self, inputs):
        x = tf.cast(inputs, tf.float32)
        x_exp = tf.expand_dims(x, axis=-1)
        c_exp = tf.expand_dims(self.centers, axis=0)
        a_safe = tf.maximum(tf.abs(self.sigmas), 1e-3)
        a_exp = tf.expand_dims(a_safe, axis=0)

        norm_sq = tf.square(x_exp - c_exp) / tf.square(a_exp)
        exponent = -0.25 * tf.reduce_sum(norm_sq, axis=1)
        return tf.exp(exponent)


class DefuzzyLayer(tf.keras.layers.Layer):
    def __init__(self, output_dim: int, **kwargs):
        super().__init__(**kwargs)
        self.output_dim = int(output_dim)

    def build(self, input_shape):
        in_dim = int(input_shape[-1])
        self.rule_weights = self.add_weight(
            name="defuzzy_rules",
            shape=(in_dim, self.output_dim),
            initializer="glorot_uniform",
            trainable=True,
        )
        self.bias = self.add_weight(
            name="defuzzy_bias",
            shape=(self.output_dim,),
            initializer="zeros",
            trainable=True,
        )
        super().build(input_shape)

    def call(self, inputs):
        x = tf.cast(inputs, tf.float32)
        return tf.matmul(x, self.rule_weights) + self.bias


def build_fuzzy_classifier(input_dim: int, fuzzy_rules: int = 12, hidden_units: int = 16) -> tf.keras.Model:
    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(input_dim,)),
        FuzzyLayer(output_dim=fuzzy_rules, name="fuzzy_layer"),
        tf.keras.layers.Dense(hidden_units, activation="relu"),
        DefuzzyLayer(output_dim=1, name="defuzzy_layer"),
        tf.keras.layers.Activation("sigmoid"),
    ])
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="binary_crossentropy",
        metrics=["accuracy"],
    )
    return model


def build_fuzzy_regressor(input_dim: int, fuzzy_rules: int = 10, hidden_units: int = 16) -> tf.keras.Model:
    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(input_dim,)),
        FuzzyLayer(output_dim=fuzzy_rules, name="fuzzy_layer"),
        tf.keras.layers.Dense(hidden_units, activation="sigmoid"),
        DefuzzyLayer(output_dim=1, name="defuzzy_layer"),
    ])
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="mse",
        metrics=["mae"],
    )
    return model