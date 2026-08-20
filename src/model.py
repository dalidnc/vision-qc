"""Convolutional Autoencoder - MVTec AD anomali tespiti icin.

Sozlesme (Gun 3'teki veri hattiyla hizali):
    Girdi : (B, 3, 256, 256) float32, [0, 1] araliginda
    Cikti : (B, 3, 256, 256) float32, (0, 1) araliginda (Sigmoid)
"""

import torch
import torch.nn as nn


class ConvAutoencoder(nn.Module):
    def __init__(self, latent_channels: int = 32):
        super().__init__()

        # ---------- ENCODER: sikistirma yolu ----------
        # Her Conv2d(k=4, s=2, p=1) blogu cozunurlugu tam yariya indirir,
        # kanal sayisini artirir: uzamsal bilgi azalirken "ne gordum"
        # bilgisi kanallara tasinir.
        self.encoder = nn.Sequential(
            nn.Conv2d(3,   32,  kernel_size=4, stride=2, padding=1),  # (B, 32, 128, 128)
            nn.ReLU(),
            nn.Conv2d(32,  64,  kernel_size=4, stride=2, padding=1),  # (B, 64,  64,  64)
            nn.ReLU(),
            nn.Conv2d(64,  128, kernel_size=4, stride=2, padding=1),  # (B, 128, 32,  32)
            nn.ReLU(),
            nn.Conv2d(128, 256, kernel_size=4, stride=2, padding=1),  # (B, 256, 16,  16)
            nn.ReLU(),
            # Bottleneck: 1x1 conv, uzamsal boyuta dokunmadan kanallari
            # 256 -> latent_channels'a sikistirir. Darbogazin genisligini
            # belirleyen ana ayar dugmesi bu.
            nn.Conv2d(256, latent_channels, kernel_size=1),           # (B, 32, 16, 16)
        )

        # ---------- DECODER: geri acma yolu (encoder'in aynasi) ----------
        # ConvTranspose2d(k=4, s=2, p=1) her katmanda boyutu ikiye katlar.
        self.decoder = nn.Sequential(
            nn.Conv2d(latent_channels, 256, kernel_size=1),           # (B, 256, 16, 16)
            nn.ReLU(),
            nn.ConvTranspose2d(256, 128, kernel_size=4, stride=2, padding=1),  # (B, 128, 32,  32)
            nn.ReLU(),
            nn.ConvTranspose2d(128, 64,  kernel_size=4, stride=2, padding=1),  # (B, 64,  64,  64)
            nn.ReLU(),
            nn.ConvTranspose2d(64,  32,  kernel_size=4, stride=2, padding=1),  # (B, 32, 128, 128)
            nn.ReLU(),
            nn.ConvTranspose2d(32,  3,   kernel_size=4, stride=2, padding=1),  # (B, 3, 256, 256)
            # Sigmoid: her pikseli (0,1)'e ezer -> girisle ayni dil.
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.encoder(x)        # sikistir
        x_hat = self.decoder(z)    # geri ac (rekonstruksiyon)
        return x_hat


# ---------- SMOKE TEST ----------
# Bu blok sadece "python src/model.py" ile dogrudan calistirilinca yurur;
# baska dosya "from src.model import ConvAutoencoder" dediginde yurumez.
if __name__ == "__main__":
    torch.manual_seed(0)

    model = ConvAutoencoder(latent_channels=32)
    model.eval()

    # Sahte batch: 4 adet rastgele "goruntu". Bu bir mimari testi,
    # gercek veriye gerek yok; DataLoader'a bile dokunmuyoruz.
    x = torch.rand(4, 3, 256, 256)

    with torch.no_grad():          # gradient takibi kapali: sadece ileri gecis
        z = model.encoder(x)
        x_hat = model(x)

    goruntu_basina_giris = 3 * 256 * 256
    goruntu_basina_latent = z.numel() // x.shape[0]
    param_sayisi = sum(p.numel() for p in model.parameters())

    print(f"girdi          : {tuple(x.shape)}")
    print(f"latent (z)     : {tuple(z.shape)}  -> goruntu basina {goruntu_basina_latent} sayi")
    print(f"cikti          : {tuple(x_hat.shape)}")
    print(f"cikti araligi  : [{x_hat.min().item():.3f}, {x_hat.max().item():.3f}]")
    print(f"sikistirma     : {goruntu_basina_giris / goruntu_basina_latent:.0f}x "
          f"({goruntu_basina_giris} -> {goruntu_basina_latent})")
    print(f"parametre      : {param_sayisi:,}")

    assert x_hat.shape == x.shape, "HATA: cikti sekli girisle ayni degil!"
    assert 0.0 <= x_hat.min().item() and x_hat.max().item() <= 1.0, "HATA: cikti [0,1] disinda!"
    print("SMOKE TEST GECTI")