"""Neural vector fields for canonical states ordered as (q, p)."""

import keras
import tensorflow as tf
from keras import layers


def build_model(hidden_layers, activation="tanh"):
    """Build a direct field predictor. An empty width list gives a linear map."""
    model = keras.Sequential([keras.Input(shape=(2,))])
    for neurons in hidden_layers:
        model.add(layers.Dense(neurons, activation=activation))
    model.add(layers.Dense(2, use_bias=bool(hidden_layers)))
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.001),
        loss="mse",
        metrics=["mae"],
    )
    return model


def hamiltonian_field(energy_fn, z):
    """Compute (dH/dp, -dH/dq) for independent states in a floating tensor."""
    with tf.GradientTape() as tape:
        tape.watch(z)
        # Each energy depends only on its own row, so one sum gives all gradients.
        total_energy = tf.reduce_sum(energy_fn(z))
    dH_dq, dH_dp = tf.unstack(tape.gradient(total_energy, z), axis=-1)
    return tf.stack([dH_dp, -dH_dq], axis=-1)
