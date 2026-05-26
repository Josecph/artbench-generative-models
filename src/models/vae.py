from __future__ import annotations

import torch
import torch.nn as nn


# ── Encoder ───────────────────────────────────────────────────────────────────
class Encoder(nn.Module):
    """
    Encoder convolucional: imagem (3, 32, 32) -> (mu, log_var) de dimensão latent_dim.
    """
    def __init__(self, latent_dim: int = 128):
        super().__init__()

        self.conv = nn.Sequential(
            # (3, 32, 32) -> (64, 16, 16)
            nn.Conv2d(3, 64, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.LeakyReLU(0.2),

            # (64, 16, 16) -> (128, 8, 8)
            nn.Conv2d(64, 128, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2),

            # (128, 8, 8) -> (256, 4, 4)
            nn.Conv2d(128, 256, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(256),
            nn.LeakyReLU(0.2),
        )

        # 256 * 4 * 4 = 4096
        self.fc_mu      = nn.Linear(256 * 4 * 4, latent_dim)
        self.fc_log_var = nn.Linear(256 * 4 * 4, latent_dim)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = self.conv(x)
        x = x.view(x.size(0), -1)
        mu      = self.fc_mu(x)
        log_var = self.fc_log_var(x)
        return mu, log_var


# ── Decoder ───────────────────────────────────────────────────────────────────
class Decoder(nn.Module):
    """
    Decoder convolucional: vetor latent_dim -> imagem (3, 32, 32).
    """
    def __init__(self, latent_dim: int = 128):
        super().__init__()

        self.fc = nn.Linear(latent_dim, 256 * 4 * 4)

        self.deconv = nn.Sequential(
            # (256, 4, 4) -> (128, 8, 8)
            nn.ConvTranspose2d(256, 128, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),

            # (128, 8, 8) -> (64, 16, 16)
            nn.ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),

            # (64, 16, 16) -> (3, 32, 32)
            nn.ConvTranspose2d(64, 3, kernel_size=4, stride=2, padding=1),
            nn.Tanh(),  # output em [-1, 1]
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        x = self.fc(z)
        x = x.view(x.size(0), 256, 4, 4)
        return self.deconv(x)


# ── VAE ───────────────────────────────────────────────────────────────────────
class VAE(nn.Module):
    """
    Variational Autoencoder para imagens 32x32 RGB.

    Métodos principais:
        forward(x)         -> (x_recon, mu, log_var)
        sample(n, device)  -> tensor de n imagens geradas em [-1, 1]
    """
    def __init__(self, latent_dim: int = 128):
        super().__init__()
        self.latent_dim = latent_dim
        self.encoder    = Encoder(latent_dim)
        self.decoder    = Decoder(latent_dim)

    def reparameterize(self, mu: torch.Tensor, log_var: torch.Tensor) -> torch.Tensor:
        """Trick de reparametrização: z = mu + eps * std."""
        std = torch.exp(0.5 * log_var)
        eps = torch.randn_like(std)
        return mu + eps * std

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mu, log_var = self.encoder(x)
        z           = self.reparameterize(mu, log_var)
        x_recon     = self.decoder(z)
        return x_recon, mu, log_var

    def sample(self, n: int, device: torch.device) -> torch.Tensor:
        """Gera n imagens novas a partir de ruído aleatório no espaço latente."""
        z = torch.randn(n, self.latent_dim, device=device)
        with torch.no_grad():
            return self.decoder(z)


# ── Loss ──────────────────────────────────────────────────────────────────────
def vae_loss(x_recon: torch.Tensor, x: torch.Tensor,
             mu: torch.Tensor, log_var: torch.Tensor,
             beta: float = 1.0) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Loss do VAE = Reconstruction Loss + beta * KL Divergence.

    beta=1.0 é o VAE standard. Valores maiores dão um VAE-beta
    com espaço latente mais organizado mas reconstruções mais suaves.

    Devolve (loss_total, recon_loss, kl_loss).
    """
    # Reconstruction loss — MSE pixel a pixel
    recon_loss = nn.functional.mse_loss(x_recon, x, reduction="mean")

    # KL Divergence — regularização do espaço latente
    kl_loss = -0.5 * torch.mean(1 + log_var - mu.pow(2) - log_var.exp())

    total = recon_loss + beta * kl_loss
    return total, recon_loss, kl_loss