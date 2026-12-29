import numpy as np


def energy_violation(model, X):

    predictions = model.predict(X, verbose=0)

    q = X[:, 0]
    p = X[:, 1]

    dq = predictions[:, 0]
    dp = predictions[:, 1]

    dH_dt = q * dq + p * dp

    return np.mean(np.abs(dH_dt))
