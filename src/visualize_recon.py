"""Egitilmis makinenin cizimine gozle bakma: orijinal, cizim, fark. Gun 4."""

import matplotlib.pyplot as plt
import numpy as np
import torch

from dataset import MVTecTrainDataset
from model import ConvAutoencoder

N = 4  # kac ornek gosterilecek

if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = ConvAutoencoder(latent_channels=32).to(device)
    model.load_state_dict(torch.load("models/autoencoder_bottle.pth",
                                     map_location=device))
    model.eval()

    dataset = MVTecTrainDataset()

    fig, axes = plt.subplots(3, N, figsize=(3 * N, 9))
    with torch.no_grad():
        for i in range(N):
            x = dataset[i].unsqueeze(0).to(device)
            x_hat = model(x)
            fark = (x - x_hat).abs().mean(dim=1)

            orijinal = np.transpose(x[0].cpu().numpy(), (1, 2, 0))
            cizim = np.transpose(x_hat[0].cpu().numpy(), (1, 2, 0))
            harita = fark[0].cpu().numpy()

            axes[0, i].imshow(orijinal)
            axes[1, i].imshow(cizim)
            axes[2, i].imshow(harita, cmap="inferno", vmin=0.0, vmax=0.3)
            for r in range(3):
                axes[r, i].axis("off")

    fig.suptitle("Ust: orijinal | Orta: makinenin cizimi | Alt: fark haritasi")
    plt.tight_layout()
    plt.show()