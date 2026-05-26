from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models


# ── Perceptual Loss ───────────────────────────────────────────────────────────
class VGGPerceptualLoss(nn.Module):
    """Loss perceptual usando features da VGG16 pré-treinada."""
    def __init__(self):
        super().__init__()
        vgg = models.vgg16(weights=models.VGG16_Weights.DEFAULT)
        # Usar as primeiras 3 camadas conv (baixo nível — texturas e bordas)
        self.features = nn.Sequential(*list(vgg.features)[:9]).eval()
        for param in self.features.parameters():
            param.requires_grad = False

    def forward(self, x_recon: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        # VGG espera imagens em [0, 1] — converter de [-1, 1]
        x_recon = (x_recon * 0.5 + 0.5).clamp(0, 1)
        x       = (x       * 0.5 + 0.5).clamp(0, 1)
        # VGG foi treinada em 224x224 — upsample de 32x32
        x_recon = F.interpolate(x_recon, size=(64, 64), mode='bilinear', align_corners=False)
        x       = F.interpolate(x,       size=(64, 64), mode='bilinear', align_corners=False)
        return F.mse_loss(self.features(x_recon), self.features(x))


# ── Encoder ───────────────────────────────────────────────────────────────────
class EncoderV2(nn.Module):
    def __init__(self, latent_dim: int = 256):
        super().__init__()
        self.conv = nn.Sequential(
            # (3, 32, 32) -> (128, 16, 16)
            nn.Conv2d(3, 128, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2),
            # (128, 16, 16) -> (256, 8, 8)
            nn.Conv2d(128, 256, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(256),
            nn.LeakyReLU(0.2),
            # (256, 8, 8) -> (512, 4, 4)
            nn.Conv2d(256, 512, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(512),
            nn.LeakyReLU(0.2),
        )
        self.fc_mu      = nn.Linear(512 * 4 * 4, latent_dim)
        self.fc_log_var = nn.Linear(512 * 4 * 4, latent_dim)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = self.conv(x)
        x = x.view(x.size(0), -1)
        return self.fc_mu(x), self.fc_log_var(x)


# ── Decoder ───────────────────────────────────────────────────────────────────
class DecoderV2(nn.Module):
    def __init__(self, latent_dim: int = 256):
        super().__init__()
        self.fc = nn.Linear(latent_dim, 512 * 4 * 4)
        self.deconv = nn.Sequential(
            # (512, 4, 4) -> (256, 8, 8)
            nn.ConvTranspose2d(512, 256, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            # (256, 8, 8) -> (128, 16, 16)
            nn.ConvTranspose2d(256, 128, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            # (128, 16, 16) -> (3, 32, 32)
            nn.ConvTranspose2d(128, 3, kernel_size=4, stride=2, padding=1),
            nn.Tanh(),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        x = self.fc(z)
        x = x.view(x.size(0), 512, 4, 4)
        return self.deconv(x)


# ── VAE v2 ────────────────────────────────────────────────────────────────────
class VAEv2(nn.Module):
    """
    VAE melhorado com:
    - latent_dim=256
    - Arquitetura maior (128 -> 256 -> 512 canais)
    - Compatível com perceptual loss no treino

    Métodos principais:
        forward(x)        -> (x_recon, mu, log_var)
        sample(n, device) -> tensor de n imagens em [-1, 1]
    """
    def __init__(self, latent_dim: int = 256):
        super().__init__()
        self.latent_dim = latent_dim
        self.encoder    = EncoderV2(latent_dim)
        self.decoder    = DecoderV2(latent_dim)

    def reparameterize(self, mu: torch.Tensor, log_var: torch.Tensor) -> torch.Tensor:
        std = torch.exp(0.5 * log_var)
        eps = torch.randn_like(std)
        return mu + eps * std

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mu, log_var = self.encoder(x)
        z           = self.reparameterize(mu, log_var)
        x_recon     = self.decoder(z)
        return x_recon, mu, log_var

    def sample(self, n: int, device: torch.device) -> torch.Tensor:
        z = torch.randn(n, self.latent_dim, device=device)
        with torch.no_grad():
            return self.decoder(z)


# ── Loss ──────────────────────────────────────────────────────────────────────
def vae_v2_loss(
    x_recon: torch.Tensor,
    x: torch.Tensor,
    mu: torch.Tensor,
    log_var: torch.Tensor,
    perceptual_loss_fn: VGGPerceptualLoss,
    beta: float = 0.5,
    perceptual_weight: float = 0.1,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Loss = MSE + perceptual_weight * Perceptual + beta * KL

    Devolve (loss_total, recon_loss, perceptual_loss, kl_loss).
    """
    recon_loss      = F.mse_loss(x_recon, x, reduction="mean")
    perceptual_loss = perceptual_loss_fn(x_recon, x)
    kl_loss         = -0.5 * torch.mean(1 + log_var - mu.pow(2) - log_var.exp())

    total = recon_loss + perceptual_weight * perceptual_loss + beta * kl_loss
    return total, recon_loss, perceptual_loss, kl_loss