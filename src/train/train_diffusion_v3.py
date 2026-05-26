from __future__ import annotations

import torch
import torch.optim as optim
from torch.utils.data import DataLoader
from pathlib import Path

from src.models.diffusion_v3 import DDPMv3

CHECKPOINTS_DIR = Path("outputs/checkpoints")
CHECKPOINTS_DIR.mkdir(parents=True, exist_ok=True)


def train_diffusion_v3(
    loader: DataLoader,
    timesteps: int = 1000,
    ch: int = 64,
    time_emb_dim: int = 128,
    epochs: int = 150,
    lr: float = 2e-4,
    device: torch.device = torch.device("cpu"),
    save_checkpoint: bool = True,
) -> tuple[DDPMv3, dict]:

    model     = DDPMv3(timesteps=timesteps, ch=ch, time_emb_dim=time_emb_dim).to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    history   = {"loss": []}
    best_loss = float("inf")

    for epoch in range(1, epochs + 1):
        model.train()
        epoch_loss = 0.0
        n_batches  = 0

        for imgs, _ in loader:
            imgs = imgs.to(device)
            optimizer.zero_grad()
            loss = model(imgs)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
            n_batches  += 1

        scheduler.step()
        epoch_loss /= n_batches
        history["loss"].append(epoch_loss)

        print(
            f"Epoch [{epoch:3d}/{epochs}] "
            f"Loss: {epoch_loss:.4f} | "
            f"LR: {scheduler.get_last_lr()[0]:.6f}"
        )

        if save_checkpoint and epoch_loss < best_loss:
            best_loss = epoch_loss
            torch.save(model.state_dict(), CHECKPOINTS_DIR / "diffusion_v3_best.pt")

    if save_checkpoint:
        torch.save(model.state_dict(), CHECKPOINTS_DIR / "diffusion_v3_final.pt")
        print(f"Checkpoints guardados em {CHECKPOINTS_DIR}")

    return model, history