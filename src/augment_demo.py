"""Augmentation'i gozle gor: AYNI goruntunun 16 rastgele varyanti. Gun 3."""

import matplotlib.pyplot as plt
import numpy as np

from dataset import MVTecTrainDataset

if __name__ == "__main__":
    dataset = MVTecTrainDataset(augment=True)

    fig, axes = plt.subplots(4, 4, figsize=(10, 10))
    for ax in axes.flat:
        img = dataset[0].numpy()             # hep ayni dosya: 0. goruntu
        img = np.transpose(img, (1, 2, 0))
        ax.imshow(img)
        ax.axis("off")

    fig.suptitle("Ayni goruntu (indeks 0), 16 rastgele varyant")
    plt.tight_layout()
    plt.show()