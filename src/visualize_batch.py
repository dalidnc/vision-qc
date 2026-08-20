"""Bir batch'i gorsellestir: hattin goruntuyu bozmadigini kanitla. Gun 3."""

import matplotlib.pyplot as plt
import numpy as np
from torch.utils.data import DataLoader

from dataset import MVTecTrainDataset

if __name__ == "__main__":
    dataset = MVTecTrainDataset()
    loader = DataLoader(dataset, batch_size=16, shuffle=True, num_workers=0)

    batch = next(iter(loader))   # ilk batch'i cek
    print(f"Batch shape: {tuple(batch.shape)}")

    fig, axes = plt.subplots(4, 4, figsize=(10, 10))
    for i, ax in enumerate(axes.flat):
        img = batch[i].numpy()               # tensor -> numpy, (3, 256, 256)
        img = np.transpose(img, (1, 2, 0))   # (C, H, W) -> (H, W, C): girisin tersi
        ax.imshow(img)
        ax.axis("off")

    fig.suptitle("Bir batch: 16 saglam (good) goruntu, 256x256")
    plt.tight_layout()
    plt.show()