from __future__ import annotations

import torch
import torch.optim as optim
from torch.utils.data import DataLoader
from pathlib import Path

from src.models.diffusion_v2 import DDPMv2, EMA

CHECKPOINTS_DIR = Path("outputs/checkpoints")
CHECKPOINTS_DIR.mkdir(parents=True, exist_ok=True)


def train_diffusion_v2(
    loader: DataLoader,
    timesteps: int = 1000,
    ch: int = 128,
    time_emb_dim: int = 256,
    epochs: int = 200,
    lr: float = 2e-4,
    ema_decay: float = 0.9999,
    device: torch.device = torch.device("cpu"),
    save_checkpoint: bool = True,
) -> tuple[DDPMv2, dict]:
    """
    Treina o DDPMv2 com cosine schedule, EMA e cosine annealing no lr.
    """
    model     = DDPMv2(timesteps=timesteps, ch=ch, time_emb_dim=time_emb_dim).to(device)
    ema       = EMA(model, decay=ema_decay)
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
            ema.update(model)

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
            # Guardar modelo com pesos EMA
            ema.apply(model)
            torch.save(
                model.state_dict(),
                CHECKPOINTS_DIR / "diffusion_v2_best.pt"
            )
            # Restaurar pesos originais para continuar treino
            model.load_state_dict(
                torch.load(CHECKPOINTS_DIR / "diffusion_v2_best.pt", map_location=device)
            )

    if save_checkpoint:
        ema.apply(model)
        torch.save(
            model.state_dict(),
            CHECKPOINTS_DIR / "diffusion_v2_final.pt"
        )
        print(f"Checkpoints guardados em {CHECKPOINTS_DIR}")

    return model, history