import unittest
from pathlib import Path

import keras
import numpy as np
import tensorflow as tf

from src import systems
from src.integration import rollout, true_rhs
from src.models import hamiltonian_field


class DynamicsTests(unittest.TestCase):
    def test_exact_fields(self):
        z = np.array([[0.2, -1.0], [1.3, 0.4]])
        for energy, field in [
            (systems.harmonic_hamiltonian, systems.harmonic_vector_field),
            (systems.pendulum_hamiltonian, systems.pendulum_vector_field),
        ]:
            dq, dp = [(energy(z + h) - energy(z - h)) / 2e-6
                      for h in np.eye(2) * 1e-6]
            np.testing.assert_allclose(field(z), np.column_stack((dp, -dq)))

    def test_autodiff(self):
        z = tf.constant([[1., 2.], [-3., 4.]])
        field = hamiltonian_field(lambda x: tf.reduce_sum(x**2, axis=1) / 2, z)
        np.testing.assert_allclose(field, systems.harmonic_vector_field(z.numpy()))

    def test_oscillator_period(self):
        t = np.linspace(0, 2 * np.pi, 101)
        np.testing.assert_allclose(rollout(true_rhs, t, [1, 0]),
                                   np.column_stack((np.cos(t), -np.sin(t))), atol=1e-6)

    def test_checkpoints(self):
        paths = list((Path(__file__).resolve().parents[1] / "models").rglob("*.keras"))
        self.assertTrue(paths)
        z = tf.constant([[0.5, 1.]])
        for path in paths:
            with self.subTest(path=path):
                model = keras.models.load_model(path, compile=False)
                field = hamiltonian_field(model, z) if path.stem == "hnn" else model(z)
                self.assertEqual(field.shape, z.shape)
                self.assertTrue(np.isfinite(field).all())
