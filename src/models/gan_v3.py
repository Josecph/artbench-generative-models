from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from src.models.gan_v2 import diff_augment


# ── Gerador v3 ────────────────────────────────────────────────────────────────
class GeneratorV3(nn.Module):
    """Gerador com camada extra: latent -> 512 -> 256 -> 128 -> 64 -> 3."""
    def __init__(self, latent_dim: int = 128, ngf: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            # (latent, 1, 1) -> (ngf*8, 4, 4)
            nn.ConvTranspose2d(latent_dim, ngf * 8, kernel_size=4, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(ngf * 8),
            nn.ReLU(True),
            # (ngf*8, 4, 4) -> (ngf*4, 8, 8)
            nn.ConvTranspose2d(ngf * 8, ngf * 4, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(ngf * 4),
            nn.ReLU(True),
            # (ngf*4, 8, 8) -> (ngf*2, 16, 16)
            nn.ConvTranspose2d(ngf * 4, ngf * 2, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(ngf * 2),
            nn.ReLU(True),
            # (ngf*2, 16, 16) -> (ngf, 32, 32)
            nn.ConvTranspose2d(ngf * 2, ngf, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(ngf),
            nn.ReLU(True),
            # (ngf, 32, 32) -> (3, 32, 32)
            nn.Conv2d(ngf, 3, kernel_size=3, stride=1, padding=1, bias=False),
            nn.Tanh(),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.net(z.view(z.size(0), -1, 1, 1))


# ── Discriminador v3 ──────────────────────────────────────────────────────────
class DiscriminatorV3(nn.Module):
    """Discriminador com camada extra e Spectral Norm: 3 -> 64 -> 128 -> 256 -> 512 -> 1."""
    def __init__(self, ndf: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            # (3, 32, 32) -> (ndf, 16, 16)
            nn.utils.spectral_norm(nn.Conv2d(3, ndf, kernel_size=4, stride=2, padding=1, bias=False)),
            nn.LeakyReLU(0.2, inplace=True),
            # (ndf, 16, 16) -> (ndf*2, 8, 8)
            nn.utils.spectral_norm(nn.Conv2d(ndf, ndf * 2, kernel_size=4, stride=2, padding=1, bias=False)),
            nn.LeakyReLU(0.2, inplace=True),
            # (ndf*2, 8, 8) -> (ndf*4, 4, 4)
            nn.utils.spectral_norm(nn.Conv2d(ndf * 2, ndf * 4, kernel_size=4, stride=2, padding=1, bias=False)),
            nn.LeakyReLU(0.2, inplace=True),
            # (ndf*4, 4, 4) -> (ndf*8, 2, 2)
            nn.utils.spectral_norm(nn.Conv2d(ndf * 4, ndf * 8, kernel_size=4, stride=2, padding=1, bias=False)),
            nn.LeakyReLU(0.2, inplace=True),
            # (ndf*8, 2, 2) -> (1, 1, 1)
            nn.utils.spectral_norm(nn.Conv2d(ndf * 8, 1, kernel_size=2, stride=1, padding=0, bias=False)),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).view(-1)


# ── DCGAN v3 ──────────────────────────────────────────────────────────────────
class DCGANv3(nn.Module):
    """
    DCGAN com arquitetura mais profunda:
    - Gerador com 5 camadas (ngf*8 -> ngf*4 -> ngf*2 -> ngf -> 3)
    - Discriminador com 5 camadas (3 -> ndf*8 -> ndf*4 -> ndf*2 -> ndf -> 1)
    - Spectral Normalization no discriminador
    - DiffAugmentation
    """
    def __init__(self, latent_dim: int = 128, ngf: int = 64, ndf: int = 64,
                 aug_policy: str = "color,translation"):
        super().__init__()
        self.latent_dim    = latent_dim
        self.aug_policy    = aug_policy
        self.generator     = GeneratorV3(latent_dim, ngf)
        self.discriminator = DiscriminatorV3(ndf)

        self.generator.apply(self._init_weights)
        self.discriminator.apply(self._init_weights)

    @staticmethod
    def _init_weights(m):
        classname = m.__class__.__name__
        if "Conv" in classname and hasattr(m, 'weight'):
            try:
                nn.init.normal_(m.weight.data, 0.0, 0.02)
            except AttributeError:
                pass
        elif "BatchNorm" in classname:
            nn.init.normal_(m.weight.data, 1.0, 0.02)
            nn.init.constant_(m.bias.data, 0)

    def discriminate(self, x: torch.Tensor) -> torch.Tensor:
        return self.discriminator(diff_augment(x, self.aug_policy))

    def sample(self, n: int, device: torch.device) -> torch.Tensor:
        z = torch.randn(n, self.latent_dim, device=device)
        with torch.no_grad():
            return self.generator(z)