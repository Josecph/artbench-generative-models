from __future__ import annotations

import torch
import torch.optim as optim
from torch.utils.data import DataLoader
from pathlib import Path
import numpy as np

from src.models.vae import VAE, vae_loss

# ── Constantes ────────────────────────────────────────────────────────────────
CHECKPOINTS_DIR = Path("outputs/checkpoints")
CHECKPOINTS_DIR.mkdir(parents=True, exist_ok=True)


# ── Loop de treino ────────────────────────────────────────────────────────────
def train_vae(
    loader: DataLoader,
    latent_dim: int = 128,
    epochs: int = 50,
    lr: float = 1e-3,
    beta: float = 1.0,
    device: torch.device = torch.device("cpu"),
    save_checkpoint: bool = True,
) -> tuple[VAE, dict]:
    """
    Treina o VAE no DataLoader fornecido.

    Parâmetros
    ----------
    loader       : DataLoader de treino
    latent_dim   : dimensão do espaço latente
    epochs       : número de épocas
    lr           : learning rate
    beta         : peso da KL divergence na loss
    device       : cuda ou cpu
    save_checkpoint : se True, guarda o melhor modelo em outputs/checkpoints/

    Devolve
    -------
    (modelo treinado, histórico de losses)
    """
    model     = VAE(latent_dim=latent_dim).to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr)

    history = {
        "loss":       [],
        "recon_loss": [],
        "kl_loss":    [],
    }

    best_loss = float("inf")

    for epoch in range(1, epochs + 1):
        model.train()
        epoch_loss       = 0.0
        epoch_recon_loss = 0.0
        epoch_kl_loss    = 0.0
        n_batches        = 0

        for imgs, _ in loader:
            imgs = imgs.to(device)

            optimizer.zero_grad()
            x_recon, mu, log_var = model(imgs)
            loss, recon_loss, kl_loss = vae_loss(x_recon, imgs, mu, log_var, beta=beta)
            loss.backward()
            optimizer.step()

            epoch_loss       += loss.item()
            epoch_recon_loss += recon_loss.item()
            epoch_kl_loss    += kl_loss.item()
            n_batches        += 1

        # Média por batch
        epoch_loss       /= n_batches
        epoch_recon_loss /= n_batches
        epoch_kl_loss    /= n_batches

        history["loss"].append(epoch_loss)
        history["recon_loss"].append(epoch_recon_loss)
        history["kl_loss"].append(epoch_kl_loss)

        print(
            f"Epoch [{epoch:3d}/{epochs}] "
            f"Loss: {epoch_loss:.4f} | "
            f"Recon: {epoch_recon_loss:.4f} | "
            f"KL: {epoch_kl_loss:.4f}"
        )

        # Guardar melhor modelo
        if save_checkpoint and epoch_loss < best_loss:
            best_loss = epoch_loss
            torch.save(
                model.state_dict(),
                CHECKPOINTS_DIR / "vae_best.pt"
            )

    # Guardar modelo final
    if save_checkpoint:
        torch.save(
            model.state_dict(),
            CHECKPOINTS_DIR / "vae_final.pt"
        )
        print(f"Checkpoints guardados em {CHECKPOINTS_DIR}")

    return model, history