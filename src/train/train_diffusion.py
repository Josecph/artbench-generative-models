from __future__ import annotations

import torch
import torch.optim as optim
from torch.utils.data import DataLoader
from pathlib import Path

from src.models.diffusion import DDPM

# ── Constantes ────────────────────────────────────────────────────────────────
CHECKPOINTS_DIR = Path("outputs/checkpoints")
CHECKPOINTS_DIR.mkdir(parents=True, exist_ok=True)


# ── Loop de treino ─────────────────────────────────────────────────────────────
def train_diffusion(
    loader: DataLoader,
    timesteps: int = 1000,
    ch: int = 64,
    time_emb_dim: int = 128,
    epochs: int = 50,
    lr: float = 2e-4,
    device: torch.device = torch.device("cpu"),
    save_checkpoint: bool = True,
) -> tuple[DDPM, dict]:
    """
    Treina o DDPM no DataLoader fornecido.

    Parâmetros
    ----------
    loader       : DataLoader de treino
    timesteps    : número de passos de difusão
    ch           : canais base da U-Net
    time_emb_dim : dimensão do embedding do timestep
    epochs       : número de épocas
    lr           : learning rate
    device       : cuda ou cpu
    save_checkpoint : se True, guarda o melhor modelo

    Devolve
    -------
    (modelo treinado, histórico de losses)
    """
    model     = DDPM(timesteps=timesteps, ch=ch, time_emb_dim=time_emb_dim).to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr)

    history    = {"loss": []}
    best_loss  = float("inf")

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

        epoch_loss /= n_batches
        history["loss"].append(epoch_loss)

        print(f"Epoch [{epoch:3d}/{epochs}] Loss: {epoch_loss:.4f}")

        if save_checkpoint and epoch_loss < best_loss:
            best_loss = epoch_loss
            torch.save(
                model.state_dict(),
                CHECKPOINTS_DIR / "diffusion_best.pt"
            )

    if save_checkpoint:
        torch.save(
            model.state_dict(),
            CHECKPOINTS_DIR / "diffusion_final.pt"
        )
        print(f"Checkpoints guardados em {CHECKPOINTS_DIR}")

    return model, history