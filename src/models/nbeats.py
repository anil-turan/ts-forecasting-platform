"""
N-BEATS: Neural Basis Expansion Analysis for Time Series.

Simplified implementation of the N-BEATS architecture (Oreshkin et al. 2020).

Key idea: Stack of blocks, each producing:
  - backcast: reconstruction of the input window
  - forecast: prediction for the horizon

The residual connection (input minus backcast) is passed to the next block,
allowing each block to specialise on the remaining signal.

Two interpretable stacks (optional):
  - Trend stack: polynomial basis expansion
  - Seasonality stack: Fourier basis expansion
"""
from __future__ import annotations

from typing import List, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset


class NBEATSBlock(nn.Module):
    def __init__(
        self,
        input_size: int,
        theta_size: int,
        horizon: int,
        hidden_units: int = 256,
        n_layers: int = 4,
    ):
        super().__init__()
        self.horizon = horizon
        layers = []
        in_dim = input_size
        for _ in range(n_layers):
            layers += [nn.Linear(in_dim, hidden_units), nn.ReLU()]
            in_dim = hidden_units
        self.fc = nn.Sequential(*layers)
        self.theta_b = nn.Linear(hidden_units, theta_size, bias=False)
        self.theta_f = nn.Linear(hidden_units, theta_size, bias=False)

        # Generic basis: identity (data-driven)
        self.register_buffer("basis_b", torch.eye(theta_size, input_size))
        self.register_buffer("basis_f", torch.eye(theta_size, horizon))

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.fc(x)
        backcast = torch.matmul(self.theta_b(h), self.basis_b[:, :x.size(1)])
        forecast  = torch.matmul(self.theta_f(h), self.basis_f)
        return backcast, forecast


class NBEATS(nn.Module):
    def __init__(
        self,
        input_size: int,
        horizon: int,
        n_stacks: int = 2,
        n_blocks: int = 3,
        hidden_units: int = 128,
        theta_size: int = 32,
    ):
        super().__init__()
        self.input_size = input_size
        self.horizon    = horizon
        self.blocks = nn.ModuleList([
            NBEATSBlock(input_size, theta_size, horizon, hidden_units)
            for _ in range(n_stacks * n_blocks)
        ])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        forecast  = torch.zeros(x.size(0), self.horizon, device=x.device)
        for block in self.blocks:
            backcast, block_fc = block(residual)
            residual = residual - backcast
            forecast = forecast + block_fc
        return forecast


def create_windows(
    series: np.ndarray,
    input_size: int,
    horizon: int,
) -> Tuple[np.ndarray, np.ndarray]:
    X, y = [], []
    for i in range(len(series) - input_size - horizon + 1):
        X.append(series[i : i + input_size])
        y.append(series[i + input_size : i + input_size + horizon])
    return np.array(X, dtype=np.float32), np.array(y, dtype=np.float32)


def train_nbeats(
    y_train: np.ndarray,
    input_size: int = 28,
    horizon: int = 7,
    epochs: int = 50,
    batch_size: int = 64,
    lr: float = 1e-3,
    device: str = "cpu",
    verbose: bool = True,
) -> Tuple[NBEATS, float, float]:
    # Normalise
    mu, sigma = y_train.mean(), y_train.std() + 1e-8
    y_norm = (y_train - mu) / sigma

    X, y = create_windows(y_norm, input_size, horizon)
    loader = DataLoader(
        TensorDataset(torch.FloatTensor(X), torch.FloatTensor(y)),
        batch_size=batch_size, shuffle=True,
    )
    model = NBEATS(input_size, horizon).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    model.train()
    for epoch in range(1, epochs + 1):
        total = 0.0
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            loss = nn.MSELoss()(model(xb), yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total += loss.item()
        scheduler.step()
        if verbose and epoch % 10 == 0:
            print(f"  Epoch {epoch:3d}/{epochs}  loss={total/len(loader):.4f}")

    return model, float(mu), float(sigma)


def nbeats_forecast(
    model: NBEATS,
    history: np.ndarray,
    mu: float,
    sigma: float,
    input_size: int = 28,
    horizon: int = 7,
    device: str = "cpu",
) -> np.ndarray:
    model.eval()
    x = (history[-input_size:] - mu) / sigma
    with torch.no_grad():
        fc = model(torch.FloatTensor(x).unsqueeze(0).to(device))
    return np.maximum(fc.squeeze().cpu().numpy() * sigma + mu, 0)
