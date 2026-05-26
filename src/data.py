from __future__ import annotations

import csv
import sys
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms as T

# ── Paths ────────────────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR  = PROJECT_ROOT / "scripts"
KAGGLE_ROOT  = PROJECT_ROOT / "ArtBench-10"
CSV_SUBSET   = PROJECT_ROOT / "student_start_pack" / "training_20_percent.csv"

if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from artbench_local_dataset import load_kaggle_artbench10_splits

# ── Constants ─────────────────────────────────────────────────────────────────
IMAGE_SIZE = 32
BATCH_SIZE = 64
NUM_WORKERS = 0  # 0 é mais seguro em notebooks


# ── Dataset wrapper ───────────────────────────────────────────────────────────
class ArtBenchDataset(Dataset):
    """Wrapper PyTorch sobre o HuggingFace dataset do ArtBench-10."""

    def __init__(self, hf_split, transform=None, indices=None):
        self.ds        = hf_split
        self.transform = transform
        self.indices   = list(range(len(hf_split))) if indices is None else list(indices)

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        real_idx = self.indices[idx]
        ex       = self.ds[real_idx]
        img      = ex["image"]
        label    = int(ex["label"])
        if self.transform:
            img = self.transform(img)
        return img, label


# ── Transforms ────────────────────────────────────────────────────────────────
def get_transform():
    """Preprocessing padrão: redimensionar, converter para tensor, normalizar para [-1, 1]."""
    return T.Compose([
        T.Resize(IMAGE_SIZE, interpolation=T.InterpolationMode.BILINEAR),
        T.CenterCrop(IMAGE_SIZE),
        T.ToTensor(),            # [0, 1]
        T.Normalize(             # [-1, 1] — padrão para modelos generativos
            mean=(0.5, 0.5, 0.5),
            std=(0.5, 0.5, 0.5),
        ),
    ])


# ── CSV subset loader ─────────────────────────────────────────────────────────
def load_subset_indices(csv_path: Path = CSV_SUBSET) -> list[int]:
    """Carrega os índices do subset de 20% a partir do CSV fornecido."""
    csv_path = Path(csv_path)
    if not csv_path.exists():
        raise FileNotFoundError(f"CSV não encontrado: {csv_path}")

    ids = []
    with open(csv_path, "r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            v = str(row.get("train_id_original", "")).strip()
            if v:
                ids.append(int(v))

    if not ids:
        raise ValueError(f"Nenhum índice encontrado em {csv_path}")

    return ids


# ── DataLoader factory ────────────────────────────────────────────────────────
def get_dataloaders(
    batch_size: int = BATCH_SIZE,
    num_workers: int = NUM_WORKERS,
    use_subset: bool = True,
    seed: int = 42,
) -> dict:
    """
    Carrega o ArtBench-10 e devolve DataLoaders prontos a usar.

    Parâmetros
    ----------
    use_subset : Se True, usa apenas os 20% definidos no CSV.
                 Se False, usa o dataset completo de treino.
    seed       : Seed para reprodutibilidade.

    Devolve
    -------
    dict com:
        "train"       : DataLoader de treino
        "test"        : DataLoader de teste
        "class_names" : lista com os 10 nomes dos estilos
        "num_classes" : 10
    """
    # Reprodutibilidade
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    # Carregar dataset
    hf_ds      = load_kaggle_artbench10_splits(KAGGLE_ROOT)
    train_hf   = hf_ds["train"]
    test_hf    = hf_ds["test"]

    class_names = list(train_hf.features["label"].names)
    transform   = get_transform()

    # Índices de treino
    if use_subset:
        train_indices = load_subset_indices()
        print(f"A usar subset de 20%: {len(train_indices)} amostras")
    else:
        train_indices = list(range(len(train_hf)))
        print(f"A usar dataset completo: {len(train_indices)} amostras")

    # Datasets
    train_ds = ArtBenchDataset(train_hf, transform=transform, indices=train_indices)
    test_ds  = ArtBenchDataset(test_hf,  transform=transform)

    # DataLoaders
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )

    return {
        "train":       train_loader,
        "test":        test_loader,
        "class_names": class_names,
        "num_classes": len(class_names),
    }