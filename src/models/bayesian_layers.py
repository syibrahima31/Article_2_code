from __future__ import annotations

import torch
from torch import nn


class BayesianLinear(nn.Module):
    def __init__(self, in_features: int, out_features: int, prior_sigma: float = 1.0) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.prior_sigma = prior_sigma

        self.weight_mu = nn.Parameter(torch.zeros(out_features, in_features))
        self.weight_rho = nn.Parameter(torch.full((out_features, in_features), -4.0))
        self.bias_mu = nn.Parameter(torch.zeros(out_features))
        self.bias_rho = nn.Parameter(torch.full((out_features,), -4.0))

    def _sample(self, mu: torch.Tensor, rho: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        sigma = torch.log1p(torch.exp(rho))
        eps = torch.randn_like(mu)
        return mu + sigma * eps, sigma

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        weight, weight_sigma = self._sample(self.weight_mu, self.weight_rho)
        bias, bias_sigma = self._sample(self.bias_mu, self.bias_rho)
        out = torch.nn.functional.linear(x, weight, bias)
        kl = self.kl_divergence(self.weight_mu, weight_sigma)
        kl = kl + self.kl_divergence(self.bias_mu, bias_sigma)
        return out, kl

    def kl_divergence(self, mu: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
        prior_var = self.prior_sigma ** 2
        var = sigma ** 2
        kl = 0.5 * ((var + mu**2) / prior_var - 1.0 + torch.log(prior_var / (var + 1e-8)))
        return kl.sum()
