"""Synthetic ECG-like benchmark with *separately controlled* uncertainties.

Validating an uncertainty decomposition on real data is circular: the ground
truth is exactly the quantity under test. This module instead generates data
from a Gaussian mixture whose posterior is available in closed form, so the
aleatoric uncertainty is *known*, and whose sample size is a free parameter, so
the epistemic uncertainty is *controlled*.

Generative model
----------------
Each class ``k`` owns a prototype beat ``mu_k`` in ``R^L`` (a sum of Gaussian
bumps standing in for P, QRS and T deflections). A sample is

.. math:: x = \\mu_k + \\sigma\\,\\varepsilon,\\qquad \\varepsilon\\sim N(0, I_L).

With equal class priors and isotropic noise the true posterior is a softmax of
the negative scaled squared distances, so the **irreducible (aleatoric)
uncertainty** ``H[p(y|x)]`` is computable exactly for every sample.

Two orthogonal knobs
--------------------
``aleatoric_level`` scales ``sigma``: more observation noise makes the classes
overlap, raising ``H[p(y|x)]`` while leaving the learning problem's sample
complexity untouched.

``epistemic_level`` shrinks the training set: fewer samples leave the model
genuinely ignorant, while the Bayes-optimal posterior -- and therefore the
aleatoric uncertainty -- is unchanged by construction.

A decomposition that is identifiable must respond to these two knobs
separately. That is the experiment the diagnostic in
:mod:`src.uq.identifiability` runs.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

# sigma at aleatoric_level=0 and =1. The low end keeps the classes almost
# separable (near-zero Bayes error); the high end makes them heavily overlap.
SIGMA_MIN = 0.35
SIGMA_MAX = 2.2

# Training-set size at epistemic_level=0 (data-rich) and =1 (data-starved).
N_TRAIN_MAX = 8192
N_TRAIN_MIN = 96


@dataclass
class SyntheticUQData:
    """A generated problem instance with its ground-truth aleatoric entropy."""

    x_train: np.ndarray
    y_train: np.ndarray
    x_test: np.ndarray
    y_test: np.ndarray
    true_aleatoric: np.ndarray   # H[p(y|x)] per test sample, nats
    sigma: float
    n_train: int
    aleatoric_level: float
    epistemic_level: float

    @property
    def mean_true_aleatoric(self) -> float:
        return float(self.true_aleatoric.mean())

    def loaders(self, batch_size: int = 128) -> tuple[DataLoader, DataLoader]:
        train = TensorDataset(
            torch.tensor(self.x_train, dtype=torch.float32),
            torch.tensor(self.y_train, dtype=torch.long),
        )
        test = TensorDataset(
            torch.tensor(self.x_test, dtype=torch.float32),
            torch.tensor(self.y_test, dtype=torch.long),
        )
        # Labels are exposed for the class-weight estimator in the training loop.
        train.labels = self.y_train.tolist()   # type: ignore[attr-defined]
        test.labels = self.y_test.tolist()     # type: ignore[attr-defined]
        return (
            DataLoader(train, batch_size=batch_size, shuffle=True),
            DataLoader(test, batch_size=batch_size, shuffle=False),
        )


def _gaussian_bump(length: int, centre: float, width: float, height: float) -> np.ndarray:
    t = np.arange(length, dtype=np.float64)
    return height * np.exp(-0.5 * ((t - centre * length) / (width * length)) ** 2)


def class_prototypes(num_classes: int, input_length: int, seed: int = 0) -> np.ndarray:
    """``(K, L)`` prototype beats, deliberately ECG-shaped but not ECG-derived."""
    rng = np.random.default_rng(seed)
    protos = np.zeros((num_classes, input_length))
    for k in range(num_classes):
        # P wave, QRS complex and T wave, each jittered per class so the classes
        # differ in morphology rather than in amplitude alone.
        protos[k] += _gaussian_bump(input_length, 0.25 + 0.03 * rng.standard_normal(), 0.035, 0.3 + 0.1 * k / num_classes)
        protos[k] += _gaussian_bump(input_length, 0.45 + 0.02 * rng.standard_normal(), 0.012, 2.0 - 0.4 * k / num_classes)
        protos[k] -= _gaussian_bump(input_length, 0.50 + 0.02 * rng.standard_normal(), 0.010, 0.8 * (k % 2))
        protos[k] += _gaussian_bump(input_length, 0.70 + 0.04 * rng.standard_normal(), 0.045, 0.5 + 0.2 * ((k + 1) % 3))
    return protos


def true_posterior(x: np.ndarray, protos: np.ndarray, sigma: float) -> np.ndarray:
    """Exact ``p(y|x)`` for the isotropic Gaussian mixture with equal priors."""
    # (B, K) squared distances; the shared -||x||^2 term cancels in the softmax.
    d2 = ((x[:, None, :] - protos[None, :, :]) ** 2).sum(axis=-1)
    logits = -d2 / (2.0 * sigma**2)
    logits -= logits.max(axis=1, keepdims=True)
    p = np.exp(logits)
    return p / p.sum(axis=1, keepdims=True)


def _entropy(p: np.ndarray) -> np.ndarray:
    return -np.sum(p * np.log(np.clip(p, 1e-12, None)), axis=-1)


def _interp(level: float, low: float, high: float) -> float:
    return float(low + (high - low) * float(np.clip(level, 0.0, 1.0)))


def make_synthetic_uq(
    aleatoric_level: float,
    epistemic_level: float,
    num_classes: int = 5,
    input_length: int = 128,
    n_test: int = 2048,
    seed: int = 0,
) -> SyntheticUQData:
    """Generate one instance at the requested (aleatoric, epistemic) setting.

    Both levels live in ``[0, 1]``: 0 is "as little as this knob allows",
    1 is "as much". The test set is drawn at the same ``sigma`` as training but
    is always full-size, so the test-time aleatoric ground truth is estimated
    precisely regardless of ``epistemic_level``.
    """
    rng = np.random.default_rng(seed)
    sigma = _interp(aleatoric_level, SIGMA_MIN, SIGMA_MAX)
    # Geometric interpolation: sample size matters on a log scale.
    n_train = int(round(np.exp(_interp(epistemic_level, np.log(N_TRAIN_MAX), np.log(N_TRAIN_MIN)))))

    protos = class_prototypes(num_classes, input_length, seed=0)  # fixed across the sweep

    def draw(n: int) -> tuple[np.ndarray, np.ndarray]:
        y = rng.integers(0, num_classes, size=n)
        x = protos[y] + sigma * rng.standard_normal((n, input_length))
        return x, y

    x_train, y_train = draw(n_train)
    x_test, y_test = draw(n_test)

    return SyntheticUQData(
        x_train=x_train.astype(np.float32),
        y_train=y_train.astype(np.int64),
        x_test=x_test.astype(np.float32),
        y_test=y_test.astype(np.int64),
        true_aleatoric=_entropy(true_posterior(x_test, protos, sigma)),
        sigma=sigma,
        n_train=n_train,
        aleatoric_level=float(aleatoric_level),
        epistemic_level=float(epistemic_level),
    )
