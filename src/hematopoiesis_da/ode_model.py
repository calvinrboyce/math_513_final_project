"""Shared Gene Regulatory Network (GRN) ODE model for Math 513.

Implements the nonlinear rate equation from the project proposal:

    dx_i / dt = alpha_i + sum_{j=1}^n W_{ij} * sigma(x_j) - gamma_i * x_i

where:
    - x_i >= 0 is the log-normalized expression level of gene i
    - alpha_i is the basal transcription rate of gene i
    - W_{ij} is the regulatory weight from gene j -> gene i
      (W_{ij} > 0 for activation, W_{ij} < 0 for repression)
    - sigma(.) is a smooth saturating activation function (logistic sigmoid or Hill)
    - gamma_i > 0 is the mRNA degradation rate of gene i
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from scipy.integrate import solve_ivp

ActivationType = Literal["sigmoid", "hill"]


@dataclass(frozen=True)
class GRNParams:
    """Container for GRN ODE parameters (alpha, W, gamma)."""

    alpha: np.ndarray  # shape (n,)
    W: np.ndarray      # shape (n, n)
    gamma: np.ndarray  # shape (n,)
    activation: ActivationType = "sigmoid"
    slope: float = 2.0
    midpoint: float = 1.0
    hill_n: float = 2.0
    hill_k: float = 1.0

    @property
    def n_genes(self) -> int:
        return int(self.alpha.shape[0])

    def to_vector(self) -> np.ndarray:
        """Flatten (alpha, W, gamma) into a 1D vector of length n + n^2 + n."""
        return np.concatenate([self.alpha, self.W.ravel(), self.gamma])

    @classmethod
    def from_vector(
        cls,
        theta: np.ndarray,
        n_genes: int,
        activation: ActivationType = "sigmoid",
        slope: float = 2.0,
        midpoint: float = 1.0,
        hill_n: float = 2.0,
        hill_k: float = 1.0,
    ) -> "GRNParams":
        """Reconstruct GRNParams from a flat 1D vector."""
        alpha = theta[:n_genes]
        W = theta[n_genes : n_genes + n_genes * n_genes].reshape(n_genes, n_genes)
        gamma = theta[n_genes + n_genes * n_genes :]
        return cls(
            alpha=alpha,
            W=W,
            gamma=gamma,
            activation=activation,
            slope=slope,
            midpoint=midpoint,
            hill_n=hill_n,
            hill_k=hill_k,
        )


def activation_fn(
    x: np.ndarray,
    kind: ActivationType = "sigmoid",
    slope: float = 2.0,
    midpoint: float = 1.0,
    hill_n: float = 2.0,
    hill_k: float = 1.0,
) -> np.ndarray:
    """Evaluate saturating transcriptional activation function sigma(x)."""
    x = np.asarray(x, dtype=float)
    if kind == "sigmoid":
        z = np.clip(slope * (x - midpoint), -40.0, 40.0)
        return 1.0 / (1.0 + np.exp(-z))
    if kind == "hill":
        xp = np.maximum(x, 0.0)
        num = np.power(xp, hill_n)
        return num / (np.power(hill_k, hill_n) + num)
    raise ValueError(f"Unknown activation kind: {kind}")


def activation_deriv(
    x: np.ndarray,
    kind: ActivationType = "sigmoid",
    slope: float = 2.0,
    midpoint: float = 1.0,
    hill_n: float = 2.0,
    hill_k: float = 1.0,
) -> np.ndarray:
    """Analytic derivative d(sigma)/dx (useful for adjoint ODEs and Jacobians)."""
    x = np.asarray(x, dtype=float)
    if kind == "sigmoid":
        s = activation_fn(x, kind="sigmoid", slope=slope, midpoint=midpoint)
        return slope * s * (1.0 - s)
    if kind == "hill":
        xp = np.maximum(x, 0.0)
        kn = np.power(hill_k, hill_n)
        xn = np.power(xp, hill_n)
        denom = (kn + xn) ** 2
        with np.errstate(divide="ignore", invalid="ignore"):
            deriv = hill_n * kn * np.power(xp, hill_n - 1.0) / denom
        return np.where(xp > 0.0, deriv, 0.0)
    raise ValueError(f"Unknown activation kind: {kind}")


def grn_rhs(t: float, x: np.ndarray, params: GRNParams) -> np.ndarray:
    """Right-hand side dx/dt of the GRN ODE."""
    del t  # autonomous ODE
    s = activation_fn(
        x,
        kind=params.activation,
        slope=params.slope,
        midpoint=params.midpoint,
        hill_n=params.hill_n,
        hill_k=params.hill_k,
    )
    return params.alpha + params.W @ s - params.gamma * x


def grn_jacobian_x(x: np.ndarray, params: GRNParams) -> np.ndarray:
    """State Jacobian df/dx of shape (n, n), for adjoint integration or EKF."""
    ds = activation_deriv(
        x,
        kind=params.activation,
        slope=params.slope,
        midpoint=params.midpoint,
        hill_n=params.hill_n,
        hill_k=params.hill_k,
    )
    # (df/dx)_{ij} = W_{ij} * sigma'(x_j) - gamma_i * delta_{ij}
    return params.W * ds[None, :] - np.diag(params.gamma)


def simulate_grn(
    x0: np.ndarray,
    t_eval: np.ndarray,
    params: GRNParams,
    method: str = "RK45",
    rtol: float = 1e-7,
    atol: float = 1e-9,
) -> np.ndarray:
    """Integrate the GRN ODE from x0 over t_eval.

    Returns array of shape (len(t_eval), n_genes).
    """
    t_eval = np.asarray(t_eval, dtype=float)
    sol = solve_ivp(
        fun=lambda t, x: grn_rhs(t, x, params),
        t_span=(float(t_eval[0]), float(t_eval[-1])),
        y0=np.asarray(x0, dtype=float),
        t_eval=t_eval,
        method=method,
        rtol=rtol,
        atol=atol,
    )
    if not sol.success:
        raise RuntimeError(f"ODE integration failed: {sol.message}")
    return sol.y.T
