"""Autoencoder egitimi: ezberden cizim oyununun 4. maddesi, tur tur. Gun 4."""

from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from dataset import MVTecTrainDataset
from model import ConvAutoencoder

EPOCHS = 30          # oyun kac tur oynanacak
BATCH_SIZE = 16      # Gun 3'teki degerin aynisi
LEARNING_RATE = 1e-3 # dugmeler her seferde ne kadar cevrilecek (adim boyu)

if __name__ == "__main__":
    torch.manual_seed(0)

    # 1) Donanim: GPU varsa GPU, yoksa CPU
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Cihaz: {device}")

    # 2) Veri hatti: Gun 3'teki hat, augment bayragi ILK KEZ ve bilerek ACIK
    dataset = MVTecTrainDataset(augment=True)
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)

    # 3) Oyunun uc parcasi: makine, puanlayici, dugme cevirici
    model = ConvAutoencoder(latent_channels=32).to(device)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

    # 4) Oyunun kendisi
    model.train()
    for epoch in range(1, EPOCHS + 1):
        toplam = 0.0
        for batch in loader:
            batch = batch.to(device)

            x_hat = model(batch)             # ciz
            loss = criterion(x_hat, batch)   # puanla: cizim orijinalden ne kadar uzak?

            optimizer.zero_grad()            # onceki adimin yon notlarini sil
            loss.backward()                  # her dugme icin "hangi yon puani dusurur" hesabi
            optimizer.step()                 # dugmeleri o yonde birazcik cevir

            toplam += loss.item() * batch.size(0)

        ortalama = toplam / len(dataset)
        print(f"Epoch {epoch:2d}/{EPOCHS}  ortalama loss: {ortalama:.5f}")

    # 5) Ogrenilen dugme konumlarini diske kaydet
    Path("models").mkdir(exist_ok=True)
    kayit_yolu = "models/autoencoder_bottle.pth"
    torch.save(model.state_dict(), kayit_yolu)
    print(f"Model kaydedildi: {kayit_yolu}")