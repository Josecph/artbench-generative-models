from __future__ import annotations

import torch
import torch.optim as optim
from torch.utils.data import DataLoader
from pathlib import Path

from src.models.vae_v2 import VAEv2, VGGPerceptualLoss, vae_v2_loss

CHECKPOINTS_DIR = Path("outputs/checkpoints")
CHECKPOINTS_DIR.mkdir(parents=True, exist_ok=True)


def train_vae_v2(
    loader: DataLoader,
    latent_dim: int = 512,
    epochs: int = 100,
    lr: float = 1e-3,
    beta: float = 0.5,
    perceptual_weight: float = 0.1,
    checkpoint_name: str = "vae_v2",
    device: torch.device = torch.device("cpu"),
    save_checkpoint: bool = True,
) -> tuple[VAEv2, dict]:

    model      = VAEv2(latent_dim=latent_dim).to(device)
    perc_loss  = VGGPerceptualLoss().to(device)
    optimizer  = optim.Adam(model.parameters(), lr=lr)
    scheduler  = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    history = {
        "loss":            [],
        "recon_loss":      [],
        "perceptual_loss": [],
        "kl_loss":         [],
    }
    best_loss = float("inf")

    for epoch in range(1, epochs + 1):
        model.train()
        epoch_loss       = 0.0
        epoch_recon      = 0.0
        epoch_perceptual = 0.0
        epoch_kl         = 0.0
        n_batches        = 0

        for imgs, _ in loader:
            imgs = imgs.to(device)

            optimizer.zero_grad()
            x_recon, mu, log_var = model(imgs)
            loss, recon_loss, perceptual_loss, kl_loss = vae_v2_loss(
                x_recon, imgs, mu, log_var, perc_loss,
                beta=beta, perceptual_weight=perceptual_weight
            )
            loss.backward()
            optimizer.step()

            epoch_loss       += loss.item()
            epoch_recon      += recon_loss.item()
            epoch_perceptual += perceptual_loss.item()
            epoch_kl         += kl_loss.item()
            n_batches        += 1

        scheduler.step()
        epoch_loss       /= n_batches
        epoch_recon      /= n_batches
        epoch_perceptual /= n_batches
        epoch_kl         /= n_batches

        history["loss"].append(epoch_loss)
        history["recon_loss"].append(epoch_recon)
        history["perceptual_loss"].append(epoch_perceptual)
        history["kl_loss"].append(epoch_kl)

        print(
            f"Epoch [{epoch:3d}/{epochs}] "
            f"Loss: {epoch_loss:.4f} | "
            f"Recon: {epoch_recon:.4f} | "
            f"Perc: {epoch_perceptual:.4f} | "
            f"KL: {epoch_kl:.4f}"
        )

        if save_checkpoint and epoch_loss < best_loss:
            best_loss = epoch_loss
            torch.save(model.state_dict(), CHECKPOINTS_DIR / f"{checkpoint_name}_best.pt")

    if save_checkpoint:
        torch.save(model.state_dict(), CHECKPOINTS_DIR / f"{checkpoint_name}_final.pt")
        print(f"Checkpoints guardados em {CHECKPOINTS_DIR}")

    return model, history