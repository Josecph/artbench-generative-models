from __future__ import annotations

import gc
import random
import numpy as np
import torch
from torch.utils.data import DataLoader
from torchmetrics.image.fid import FrechetInceptionDistance
from torchmetrics.image.kid import KernelInceptionDistance

# ── Constantes ────────────────────────────────────────────────────────────────
N_SAMPLES       = 5000
N_SEEDS         = 10
KID_SUBSETS     = 50
KID_SUBSET_SIZE = 100
EVAL_BATCH_SIZE = 64


# ── Helpers ───────────────────────────────────────────────────────────────────
def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def to_uint8(tensor: torch.Tensor) -> torch.Tensor:
    """Converte tensor de [-1, 1] para uint8 [0, 255]."""
    return ((tensor * 0.5 + 0.5) * 255).clamp(0, 255).to(torch.uint8)


# ── Métricas ──────────────────────────────────────────────────────────────────
def compute_fid_kid(
    model,
    loader: DataLoader,
    device: torch.device,
    n_samples: int = N_SAMPLES,
) -> tuple[float, float, float]:
    """
    Calcula FID e KID em batches para poupar memória.
    Devolve (fid, kid_mean, kid_std).
    """
    fid = FrechetInceptionDistance(normalize=False).to(device)
    kid = KernelInceptionDistance(
        subset_size=KID_SUBSET_SIZE,
        normalize=False,
    ).to(device)

    # ── Imagens reais em batches ──
    collected = 0
    for imgs, _ in loader:
        if collected >= n_samples:
            break
        batch = imgs.to(device)
        batch = to_uint8(batch)
        fid.update(batch, real=True)
        kid.update(batch, real=True)
        collected += batch.shape[0]
        if collected % 500 == 0:
            print(f"    Reais: {collected}/{n_samples}")

    # ── Imagens falsas em batches ──
    model.eval()
    generated = 0
    with torch.no_grad():
        while generated < n_samples:
            current_batch = min(EVAL_BATCH_SIZE, n_samples - generated)
            samples = model.sample(current_batch, device)
            samples = to_uint8(samples.cpu().to(device))
            fid.update(samples, real=False)
            kid.update(samples, real=False)
            generated += current_batch
            if generated % 500 == 0:
                print(f"    Geradas: {generated}/{n_samples}")

    fid_score = fid.compute().item()
    kid_mean, kid_std = kid.compute()

    # Libertar memória das métricas
    del fid, kid
    gc.collect()
    torch.cuda.empty_cache()

    return fid_score, kid_mean.item(), kid_std.item()


# ── Protocolo principal ───────────────────────────────────────────────────────
def evaluate_model(
    model,
    loader: DataLoader,
    device: torch.device,
    n_samples: int = N_SAMPLES,
    n_seeds: int = N_SEEDS,
    model_name: str = "model",
) -> dict:
    """
    Protocolo completo de avaliação com n_seeds repetições.
    """
    fid_scores = []
    kid_means  = []
    kid_stds   = []

    for i, seed in enumerate(range(n_seeds)):
        print(f"  [{model_name}] Seed {i+1}/{n_seeds} (seed={seed})...")
        set_seed(seed)

        # Limpar memória entre seeds
        gc.collect()
        torch.cuda.empty_cache()

        fid, kid_mean, kid_std = compute_fid_kid(model, loader, device, n_samples)

        fid_scores.append(fid)
        kid_means.append(kid_mean)
        kid_stds.append(kid_std)

        print(f"    FID: {fid:.2f} | KID: {kid_mean:.4f} ± {kid_std:.4f}")

    results = {
        "model":      model_name,
        "fid_mean":   float(np.mean(fid_scores)),
        "fid_std":    float(np.std(fid_scores)),
        "kid_mean":   float(np.mean(kid_means)),
        "kid_std":    float(np.std(kid_stds)),
        "fid_scores": fid_scores,
        "kid_means":  kid_means,
        "kid_stds":   kid_stds,
    }

    print(f"\n  [{model_name}] Resultado final:")
    print(f"    FID: {results['fid_mean']:.2f} ± {results['fid_std']:.2f}")
    print(f"    KID: {results['kid_mean']:.4f} ± {results['kid_std']:.4f}")

    return results