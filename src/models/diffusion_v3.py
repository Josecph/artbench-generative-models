from __future__ import annotations

import math
import torch
import torch.nn as nn
from src.models.diffusion import DDPM


def cosine_beta_schedule(timesteps: int, s: float = 0.008) -> torch.Tensor:
    steps  = timesteps + 1
    x      = torch.linspace(0, timesteps, steps)
    alphas = torch.cos(((x / timesteps) + s) / (1 + s) * math.pi * 0.5) ** 2
    alphas = alphas / alphas[0]
    betas  = 1 - (alphas[1:] / alphas[:-1])
    return betas.clamp(0, 0.999)


class DDPMv3(DDPM):
    """
    DDPM com cosine schedule em vez do linear.
    Herda tudo do DDPM original — só muda o schedule de betas.
    """
    def __init__(self, timesteps: int = 1000, ch: int = 64, time_emb_dim: int = 128):
        super().__init__(timesteps=timesteps, ch=ch, time_emb_dim=time_emb_dim)

        # Substituir o schedule linear pelo cosine
        betas      = cosine_beta_schedule(timesteps)
        alphas     = 1.0 - betas
        alphas_bar = torch.cumprod(alphas, dim=0)

        # Re-registar os buffers com os novos valores
        self.register_buffer("betas",      betas)
        self.register_buffer("alphas",     alphas)
        self.register_buffer("alphas_bar", alphas_bar)