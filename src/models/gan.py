from __future__ import annotations

import torch
import torch.nn as nn


# ── Gerador ───────────────────────────────────────────────────────────────────
class Generator(nn.Module):
    """
    Gerador DCGAN: ruído (latent_dim,) -> imagem (3, 32, 32).
    """
    def __init__(self, latent_dim: int = 128, ngf: int = 64):
        super().__init__()

        self.net = nn.Sequential(
            # (latent_dim, 1, 1) -> (ngf*4, 4, 4)
            nn.ConvTranspose2d(latent_dim, ngf * 4, kernel_size=4, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(ngf * 4),
            nn.ReLU(True),

            # (ngf*4, 4, 4) -> (ngf*2, 8, 8)
            nn.ConvTranspose2d(ngf * 4, ngf * 2, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(ngf * 2),
            nn.ReLU(True),

            # (ngf*2, 8, 8) -> (ngf, 16, 16)
            nn.ConvTranspose2d(ngf * 2, ngf, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(ngf),
            nn.ReLU(True),

            # (ngf, 16, 16) -> (3, 32, 32)
            nn.ConvTranspose2d(ngf, 3, kernel_size=4, stride=2, padding=1, bias=False),
            nn.Tanh(),  # output em [-1, 1]
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        # z shape: (batch, latent_dim) -> (batch, latent_dim, 1, 1)
        z = z.view(z.size(0), -1, 1, 1)
        return self.net(z)


# ── Discriminador ─────────────────────────────────────────────────────────────
class Discriminator(nn.Module):
    """
    Discriminador DCGAN: imagem (3, 32, 32) -> probabilidade real/falso.
    """
    def __init__(self, ndf: int = 64):
        super().__init__()

        self.net = nn.Sequential(
            # (3, 32, 32) -> (ndf, 16, 16)
            nn.Conv2d(3, ndf, kernel_size=4, stride=2, padding=1, bias=False),
            nn.LeakyReLU(0.2, inplace=True),

            # (ndf, 16, 16) -> (ndf*2, 8, 8)
            nn.Conv2d(ndf, ndf * 2, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(ndf * 2),
            nn.LeakyReLU(0.2, inplace=True),

            # (ndf*2, 8, 8) -> (ndf*4, 4, 4)
            nn.Conv2d(ndf * 2, ndf * 4, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(ndf * 4),
            nn.LeakyReLU(0.2, inplace=True),

            # (ndf*4, 4, 4) -> (1, 1, 1)
            nn.Conv2d(ndf * 4, 1, kernel_size=4, stride=1, padding=0, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).view(-1)


# ── DCGAN ─────────────────────────────────────────────────────────────────────
class DCGAN(nn.Module):
    """
    DCGAN completo com Gerador e Discriminador.

    Métodos principais:
        sample(n, device) -> tensor de n imagens geradas em [-1, 1]
    """
    def __init__(self, latent_dim: int = 128, ngf: int = 64, ndf: int = 64):
        super().__init__()
        self.latent_dim    = latent_dim
        self.generator     = Generator(latent_dim, ngf)
        self.discriminator = Discriminator(ndf)

        # Inicialização de pesos — padrão DCGAN
        self.generator.apply(self._init_weights)
        self.discriminator.apply(self._init_weights)

    @staticmethod
    def _init_weights(m):
        """Inicialização de pesos conforme o paper original do DCGAN."""
        classname = m.__class__.__name__
        if "Conv" in classname:
            nn.init.normal_(m.weight.data, 0.0, 0.02)
        elif "BatchNorm" in classname:
            nn.init.normal_(m.weight.data, 1.0, 0.02)
            nn.init.constant_(m.bias.data, 0)

    def sample(self, n: int, device: torch.device) -> torch.Tensor:
        """Gera n imagens novas a partir de ruído aleatório."""
        z = torch.randn(n, self.latent_dim, device=device)
        with torch.no_grad():
            return self.generator(z)