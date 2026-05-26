from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


# ── DiffAugmentation ──────────────────────────────────────────────────────────
def rand_brightness(x: torch.Tensor) -> torch.Tensor:
    x = x + (torch.rand(x.size(0), 1, 1, 1, device=x.device) - 0.5)
    return x

def rand_saturation(x: torch.Tensor) -> torch.Tensor:
    mean = x.mean(dim=1, keepdim=True)
    x = (x - mean) * (torch.rand(x.size(0), 1, 1, 1, device=x.device) * 2) + mean
    return x

def rand_contrast(x: torch.Tensor) -> torch.Tensor:
    mean = x.mean(dim=[1, 2, 3], keepdim=True)
    x = (x - mean) * (torch.rand(x.size(0), 1, 1, 1, device=x.device) + 0.5) + mean
    return x

def rand_translation(x: torch.Tensor, ratio: float = 0.125) -> torch.Tensor:
    shift = int(x.size(2) * ratio + 0.5)
    tx = torch.randint(-shift, shift + 1, (x.size(0),), device=x.device).float()
    ty = torch.randint(-shift, shift + 1, (x.size(0),), device=x.device).float()

    theta = torch.zeros(x.size(0), 2, 3, device=x.device)
    theta[:, 0, 0] = 1.0
    theta[:, 1, 1] = 1.0
    theta[:, 0, 2] = tx / (x.size(3) / 2)
    theta[:, 1, 2] = ty / (x.size(2) / 2)

    grid = F.affine_grid(theta, x.size(), align_corners=True)
    return F.grid_sample(x, grid, padding_mode='reflection', align_corners=True)

def rand_cutout(x: torch.Tensor, ratio: float = 0.5) -> torch.Tensor:
    cutout_size = int(x.size(2) * ratio + 0.5), int(x.size(3) * ratio + 0.5)
    offset_x = torch.randint(0, x.size(2) + (1 - cutout_size[0] % 2), (x.size(0), 1, 1), device=x.device)
    offset_y = torch.randint(0, x.size(3) + (1 - cutout_size[1] % 2), (x.size(0), 1, 1), device=x.device)
    grid_x = torch.arange(cutout_size[0], device=x.device).unsqueeze(0).unsqueeze(0) + offset_x
    grid_y = torch.arange(cutout_size[1], device=x.device).unsqueeze(0).unsqueeze(0) + offset_y
    grid_x = grid_x.clamp(0, x.size(2) - 1)
    grid_y = grid_y.clamp(0, x.size(3) - 1)
    mask = torch.ones_like(x)
    mask[:, :, grid_x.squeeze(), grid_y.squeeze()] = 0
    return x * mask


AUGMENT_FNS = {
    "color":       [rand_brightness, rand_saturation, rand_contrast],
    "translation": [rand_translation],
    "cutout":      [rand_cutout],
}

def diff_augment(x: torch.Tensor, policy: str = "color,translation,cutout") -> torch.Tensor:
    """Aplica DiffAugmentation ao tensor x."""
    for p in policy.split(","):
        for fn in AUGMENT_FNS[p.strip()]:
            x = fn(x)
    return x


# ── Gerador ───────────────────────────────────────────────────────────────────
class GeneratorV2(nn.Module):
    def __init__(self, latent_dim: int = 128, ngf: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.ConvTranspose2d(latent_dim, ngf * 4, kernel_size=4, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(ngf * 4),
            nn.ReLU(True),
            nn.ConvTranspose2d(ngf * 4, ngf * 2, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(ngf * 2),
            nn.ReLU(True),
            nn.ConvTranspose2d(ngf * 2, ngf, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(ngf),
            nn.ReLU(True),
            nn.ConvTranspose2d(ngf, 3, kernel_size=4, stride=2, padding=1, bias=False),
            nn.Tanh(),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.net(z.view(z.size(0), -1, 1, 1))


# ── Discriminador com Spectral Norm ───────────────────────────────────────────
class DiscriminatorV2(nn.Module):
    def __init__(self, ndf: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.utils.spectral_norm(nn.Conv2d(3, ndf, kernel_size=4, stride=2, padding=1, bias=False)),
            nn.LeakyReLU(0.2, inplace=True),
            nn.utils.spectral_norm(nn.Conv2d(ndf, ndf * 2, kernel_size=4, stride=2, padding=1, bias=False)),
            nn.LeakyReLU(0.2, inplace=True),
            nn.utils.spectral_norm(nn.Conv2d(ndf * 2, ndf * 4, kernel_size=4, stride=2, padding=1, bias=False)),
            nn.LeakyReLU(0.2, inplace=True),
            nn.utils.spectral_norm(nn.Conv2d(ndf * 4, 1, kernel_size=4, stride=1, padding=0, bias=False)),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).view(-1)


# ── DCGAN v2 ──────────────────────────────────────────────────────────────────
class DCGANv2(nn.Module):
    """
    DCGAN melhorado com:
    - DiffAugmentation no discriminador
    - Spectral Normalization no discriminador

    Métodos principais:
        sample(n, device) -> tensor de n imagens geradas em [-1, 1]
    """
    def __init__(self, latent_dim: int = 128, ngf: int = 64, ndf: int = 64,
                 aug_policy: str = "color,translation,cutout"):
        super().__init__()
        self.latent_dim    = latent_dim
        self.aug_policy    = aug_policy
        self.generator     = GeneratorV2(latent_dim, ngf)
        self.discriminator = DiscriminatorV2(ndf)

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
        """Aplica DiffAug antes do discriminador."""
        return self.discriminator(diff_augment(x, self.aug_policy))

    def sample(self, n: int, device: torch.device) -> torch.Tensor:
        z = torch.randn(n, self.latent_dim, device=device)
        with torch.no_grad():
            return self.generator(z)