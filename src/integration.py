import numpy as np
import tensorflow as tf
from scipy.integrate import solve_ivp
from .systems import harmonic_vector_field


def true_rhs(_, z):
    return harmonic_vector_field(z)


def learned_rhs(model):
    @tf.function(input_signature=[tf.TensorSpec((1, 2), tf.float32)])
    def predict_field(state):
        return model(state, training=False)[0]

    def rhs(_, z):
        state = z[None, :].astype(np.float32)
        return predict_field(state).numpy()

    return rhs


def rollout(rhs, t, z0):
    result = solve_ivp(
        rhs, (t[0], t[-1]), z0, t_eval=t,
        rtol=1e-7, atol=1e-9,
    )
    if not result.success:
        raise RuntimeError(result.message)
    return result.y.T
