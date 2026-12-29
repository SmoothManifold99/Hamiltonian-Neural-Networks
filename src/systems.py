import numpy as np
from sklearn.model_selection import train_test_split


def harmonic_hamiltonian(z):
    return 0.5 * np.sum(np.square(z), axis=-1)


def harmonic_vector_field(z):
    return np.stack((z[..., 1], -z[..., 0]), axis=-1)


def harmonic_data(n=10000, seed=42):
    rng = np.random.default_rng(seed)
    x = rng.uniform(-3, 3, (2, n)).T.copy()
    y = harmonic_vector_field(x)
    train, rest, labels, targets = train_test_split(x, y, test_size=.30, random_state=seed)
    val, test, yval, ytest = train_test_split(rest, targets, test_size=.50, random_state=seed)
    return train, val, test, labels, yval, ytest


def pendulum_hamiltonian(z):
    q = z[..., 0]
    p = z[..., 1]

    return 0.5 * p**2 + 1 - np.cos(q)


def pendulum_vector_field(z):
    q = z[..., 0]
    p = z[..., 1]

    dq = p
    dp = -np.sin(q)

    return np.stack([dq, dp], axis=-1)
