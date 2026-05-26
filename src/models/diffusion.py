from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


# ── U-Net Building Blocks ─────────────────────────────────────────────────────
class SinusoidalPositionEmbeddings(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        device   = t.device
        half_dim = self.dim // 2
        emb = np.log(10000) / (half_dim - 1)
        emb = torch.exp(torch.arange(half_dim, device=device) * -emb)
        emb = t[:, None].float() * emb[None, :]
        return torch.cat([emb.sin(), emb.cos()], dim=-1)


def num_groups(channels: int) -> int:
    """Escolhe o número de grupos para GroupNorm compatível com o nº de canais."""
    for g in [8, 4, 2, 1]:
        if channels % g == 0:
            return g
    return 1


class ResBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, time_emb_dim: int):
        super().__init__()

        self.time_mlp = nn.Sequential(
            nn.SiLU(),
            nn.Linear(time_emb_dim, out_ch),
        )
        self.block1 = nn.Sequential(
            nn.GroupNorm(num_groups(in_ch), in_ch),
            nn.SiLU(),
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1),
        )
        self.block2 = nn.Sequential(
            nn.GroupNorm(num_groups(out_ch), out_ch),
            nn.SiLU(),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1),
        )
        self.shortcut = nn.Conv2d(in_ch, out_ch, kernel_size=1) if in_ch != out_ch else nn.Identity()

    def forward(self, x: torch.Tensor, t_emb: torch.Tensor) -> torch.Tensor:
        h = self.block1(x)
        h = h + self.time_mlp(t_emb)[:, :, None, None]
        h = self.block2(h)
        return h + self.shortcut(x)


class Downsample(nn.Module):
    def __init__(self, ch: int):
        super().__init__()
        self.conv = nn.Conv2d(ch, ch, kernel_size=4, stride=2, padding=1)

    def forward(self, x):
        return self.conv(x)


class Upsample(nn.Module):
    def __init__(self, ch: int):
        super().__init__()
        self.conv = nn.ConvTranspose2d(ch, ch, kernel_size=4, stride=2, padding=1)

    def forward(self, x):
        return self.conv(x)


# ── U-Net ─────────────────────────────────────────────────────────────────────
class UNet(nn.Module):
    def __init__(self, ch: int = 64, time_emb_dim: int = 128):
        super().__init__()

        self.time_mlp = nn.Sequential(
            SinusoidalPositionEmbeddings(time_emb_dim),
            nn.Linear(time_emb_dim, time_emb_dim),
            nn.SiLU(),
        )

        # Encoder
        self.conv_in     = nn.Conv2d(3, ch, kernel_size=3, padding=1)
        self.down1       = ResBlock(ch,     ch * 2, time_emb_dim)
        self.downsample1 = Downsample(ch * 2)
        self.down2       = ResBlock(ch * 2, ch * 4, time_emb_dim)
        self.downsample2 = Downsample(ch * 4)

        # Bottleneck
        self.mid1 = ResBlock(ch * 4, ch * 4, time_emb_dim)
        self.mid2 = ResBlock(ch * 4, ch * 4, time_emb_dim)

        # Decoder
        self.upsample1 = Upsample(ch * 4)
        self.up1       = ResBlock(ch * 4 + ch * 2, ch * 2, time_emb_dim)
        self.upsample2 = Upsample(ch * 2)
        self.up2       = ResBlock(ch * 2 + ch,     ch,     time_emb_dim)

        # Output
        self.conv_out = nn.Sequential(
            nn.GroupNorm(num_groups(ch), ch),
            nn.SiLU(),
            nn.Conv2d(ch, 3, kernel_size=3, padding=1),
        )

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        t_emb = self.time_mlp(t)

        x1 = self.conv_in(x)
        x2 = self.down1(x1, t_emb)
        x2 = self.downsample1(x2)
        x3 = self.down2(x2, t_emb)
        x3 = self.downsample2(x3)

        x3 = self.mid1(x3, t_emb)
        x3 = self.mid2(x3, t_emb)

        x = self.upsample1(x3)
        x = torch.cat([x, x2], dim=1)
        x = self.up1(x, t_emb)
        x = self.upsample2(x)
        x = torch.cat([x, x1], dim=1)
        x = self.up2(x, t_emb)

        return self.conv_out(x)


# ── DDPM ──────────────────────────────────────────────────────────────────────
class DDPM(nn.Module):
    def __init__(self, timesteps: int = 1000, ch: int = 64, time_emb_dim: int = 128):
        super().__init__()
        self.timesteps = timesteps
        self.unet      = UNet(ch=ch, time_emb_dim=time_emb_dim)

        self.register_buffer("betas",      torch.linspace(1e-4, 0.02, timesteps))
        self.register_buffer("alphas",     1.0 - self.betas)
        self.register_buffer("alphas_bar", torch.cumprod(self.alphas, dim=0))

    def q_sample(self, x0: torch.Tensor, t: torch.Tensor, noise: torch.Tensor) -> torch.Tensor:
        ab = self.alphas_bar[t][:, None, None, None]
        return torch.sqrt(ab) * x0 + torch.sqrt(1 - ab) * noise

    def forward(self, x0: torch.Tensor) -> torch.Tensor:
        batch_size = x0.size(0)
        t     = torch.randint(0, self.timesteps, (batch_size,), device=x0.device)
        noise = torch.randn_like(x0)
        x_t   = self.q_sample(x0, t, noise)
        noise_pred = self.unet(x_t, t)
        return F.mse_loss(noise_pred, noise)

    @torch.no_grad()
    def sample(self, n: int, device: torch.device) -> torch.Tensor:
        x = torch.randn(n, 3, 32, 32, device=device)
        for t in reversed(range(self.timesteps)):
            t_batch = torch.full((n,), t, device=device, dtype=torch.long)
            beta    = self.betas[t]
            alpha   = self.alphas[t]
            ab      = self.alphas_bar[t]
            noise_pred = self.unet(x, t_batch)
            x = (1 / torch.sqrt(alpha)) * (
                x - (beta / torch.sqrt(1 - ab)) * noise_pred
            )
            if t > 0:
                x = x + torch.sqrt(beta) * torch.randn_like(x)
        return x.clamp(-1, 1)