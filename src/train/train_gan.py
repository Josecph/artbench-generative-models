from __future__ import annotations

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from pathlib import Path
import numpy as np

from src.models.gan import DCGAN

# ── Constantes ────────────────────────────────────────────────────────────────
CHECKPOINTS_DIR = Path("outputs/checkpoints")
CHECKPOINTS_DIR.mkdir(parents=True, exist_ok=True)

criterion = nn.BCELoss()


# ── Loop de treino ─────────────────────────────────────────────────────────────
def train_gan(
    loader: DataLoader,
    latent_dim: int = 128,
    ngf: int = 64,
    ndf: int = 64,
    epochs: int = 50,
    lr: float = 2e-4,
    beta1: float = 0.5,
    device: torch.device = torch.device("cpu"),
    save_checkpoint: bool = True,
) -> tuple[DCGAN, dict]:
    """
    Treina o DCGAN no DataLoader fornecido.

    Parâmetros
    ----------
    loader      : DataLoader de treino
    latent_dim  : dimensão do ruído de entrada do gerador
    ngf         : filtros do gerador
    ndf         : filtros do discriminador
    epochs      : número de épocas
    lr          : learning rate (2e-4 é o padrão DCGAN)
    beta1       : beta1 do Adam (0.5 é o padrão DCGAN)
    device      : cuda ou cpu
    save_checkpoint : se True, guarda o melhor modelo

    Devolve
    -------
    (modelo treinado, histórico de losses)
    """
    model = DCGAN(latent_dim=latent_dim, ngf=ngf, ndf=ndf).to(device)

    opt_g = optim.Adam(model.generator.parameters(),     lr=lr, betas=(beta1, 0.999))
    opt_d = optim.Adam(model.discriminator.parameters(), lr=lr, betas=(beta1, 0.999))

    history = {
        "loss_g": [],
        "loss_d": [],
    }

    best_loss_g = float("inf")

    for epoch in range(1, epochs + 1):
        model.train()
        epoch_loss_g = 0.0
        epoch_loss_d = 0.0
        n_batches    = 0

        for imgs, _ in loader:
            imgs = imgs.to(device)
            batch_size = imgs.size(0)

            real_labels = torch.ones(batch_size,  device=device)
            fake_labels = torch.zeros(batch_size, device=device)

            # ── Treinar Discriminador ──────────────────────────────────────
            opt_d.zero_grad()

            # Loss com imagens reais
            pred_real = model.discriminator(imgs)
            loss_d_real = criterion(pred_real, real_labels)

            # Loss com imagens falsas
            z = torch.randn(batch_size, latent_dim, device=device)
            fake_imgs = model.generator(z).detach()  # detach para não treinar o gerador aqui
            pred_fake = model.discriminator(fake_imgs)
            loss_d_fake = criterion(pred_fake, fake_labels)

            loss_d = (loss_d_real + loss_d_fake) * 0.5
            loss_d.backward()
            opt_d.step()

            # ── Treinar Gerador ────────────────────────────────────────────
            opt_g.zero_grad()

            z = torch.randn(batch_size, latent_dim, device=device)
            fake_imgs = model.generator(z)
            pred_fake = model.discriminator(fake_imgs)

            # O gerador quer enganar o discriminador -> labels reais
            loss_g = criterion(pred_fake, real_labels)
            loss_g.backward()
            opt_g.step()

            epoch_loss_g += loss_g.item()
            epoch_loss_d += loss_d.item()
            n_batches    += 1

        epoch_loss_g /= n_batches
        epoch_loss_d /= n_batches

        history["loss_g"].append(epoch_loss_g)
        history["loss_d"].append(epoch_loss_d)

        print(
            f"Epoch [{epoch:3d}/{epochs}] "
            f"Loss G: {epoch_loss_g:.4f} | "
            f"Loss D: {epoch_loss_d:.4f}"
        )

        # Guardar melhor modelo (baseado na loss do gerador)
        if save_checkpoint and epoch_loss_g < best_loss_g:
            best_loss_g = epoch_loss_g
            torch.save(
                model.state_dict(),
                CHECKPOINTS_DIR / "gan_best.pt"
            )

    # Guardar modelo final
    if save_checkpoint:
        torch.save(
            model.state_dict(),
            CHECKPOINTS_DIR / "gan_final.pt"
        )
        print(f"Checkpoints guardados em {CHECKPOINTS_DIR}")

    return model, history