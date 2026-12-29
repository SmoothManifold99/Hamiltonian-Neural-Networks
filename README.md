# Hamiltonian Neural Networks

How much physics does a neural network learn from examples of motion? This project compares two ways to predict motion in phase space. A direct network predicts velocity and force. A Hamiltonian neural network (HNN) learns a scalar energy and differentiates it to obtain both components of the vector field.

The harmonic oscillator is a useful sanity check. Its equations are linear, and a four-parameter linear model reached a [validation MSE of 3.35 × 10⁻¹⁴](results/harmonic_oscillator.csv). The nonlinear pendulum adds a harder question. Does the model give the same answer when the angle changes by a full turn?

![Pendulum phase portrait showing the boundary between oscillation and rotation](figures/nonlinear_pendulum/phase_portrait.png)

## What changed when we encoded the angle?

The periodic HNN represents the state as $(\cos q, \sin q, p)$ inside the energy network. Differentiation still uses the original coordinates $(q,p)$.

| Pendulum model | Test MSE | Mean absolute divergence | Periodicity error |
| --- | ---: | ---: | ---: |
| Direct network | 2.71e-5 | 4.65e-3 | 2.85 |
| HNN | 5.97e-6 | 2.96e-8 | 0.651 |
| Periodic HNN | 4.66e-6 | 3.01e-8 | 2.27e-7 |

In this [seed 42 comparison](results/pendulum/periodic_comparison.csv), both HNNs had near-zero divergence. Only the periodic HNN gave nearly identical predictions after shifting the angle by $2\pi$. Periodicity error is the mean Euclidean distance between the original and shifted predictions.

The [five-seed comparison](results/pendulum/seed_summary.csv) covers the direct network and standard HNN only. The periodic comparison and [sample-size experiment](results/pendulum/sample_efficiency.csv) each use one seed. A Hamiltonian field preserves its learned energy in continuous time. The learned energy can differ from the physical energy, and numerical integration can introduce drift.

## Explore the experiments

The notebooks include saved plots and commentary. Start with the pendulum for the main comparison, or follow the oscillator experiments in order.

| Notebook | Experiment |
| --- | --- |
| [01 · Learning vector fields](notebooks/01_learning_vector_fields.ipynb) | Train six oscillator architectures and save the linear and wide models. |
| [02 · Long-term dynamics](notebooks/02_long_term_dynamics.ipynb) | Use the included checkpoints to compare trajectories, energy and phase over ten periods. |
| [03 · Hamiltonian neural networks](notebooks/03_hamiltonian_neural_networks.ipynb) | Train an energy network and compare its derivatives with the two baselines. |
| [04 · Nonlinear pendulum](notebooks/04_nonlinear_pendulum.ipynb) | Run the independent pendulum study, including seed comparisons, angular extrapolation and sample efficiency. |

## Run locally

Use Python 3.11. From the repository root on macOS or Linux, run

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

Open a notebook in VS Code with the Jupyter extension and select the new environment as its kernel. Run cells in order from the repository root or the notebooks directory. Notebook 02 needs no training. Notebook 04 trains multiple models for up to 500 epochs per fit.

Training can overwrite files in [models](models), [results](results) and [figures](figures). The oscillator checkpoints were retrained separately from the saved notebook outputs. Expect some numerical variation. The historical sample-size CSV counts an unused 1,185-parameter network in the periodic model total. The active energy network has 1,217 parameters.

The [Python modules](src) contain the exact systems, integration routines, model builders, training helper and oscillator energy metric. To reuse the oscillator HNN, load the scalar model and differentiate it with respect to the input.

```python
import keras
import tensorflow as tf
from src.models import hamiltonian_field

energy = keras.models.load_model("models/hnn.keras", compile=False)
state = tf.constant([[1.0, 0.0]], dtype=tf.float32)
print(hamiltonian_field(energy, state))
```

Keras may warn about a missing gradient for the final energy bias. Adding a constant to the energy leaves its derivatives unchanged, so field observations cannot determine that bias.
