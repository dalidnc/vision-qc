from pathlib import Path

import cv2
import numpy as np
import matplotlib.pyplot as plt

# ----- Ayarlar -----
KATEGORI = "bottle"
VERI_KOKU = Path("data") / "mvtec" / KATEGORI

# ----- Güvenlik kontrolü -----
if not VERI_KOKU.exists():
    raise SystemExit(
        f"Klasör bulunamadı: {VERI_KOKU}\n"
        "Bu scripti proje kökünden çalıştır: python src\\explore_dataset.py"
    )

# ----- 1) Envanter: hangi klasörde kaç görüntü var? -----
print(f"=== {KATEGORI} envanteri ===")
for bolum in ["train", "test", "ground_truth"]:
    for alt_klasor in sorted((VERI_KOKU / bolum).iterdir()):
        if alt_klasor.is_dir():
            adet = len(list(alt_klasor.glob("*.png")))
            print(f"{bolum}/{alt_klasor.name}: {adet} görüntü")

# ----- 2) Örnekleri seç: bir sağlam, bir kusurlu, kusurlunun maskesi -----
saglam_yol = sorted((VERI_KOKU / "train" / "good").glob("*.png"))[0]
kusurlu_yol = sorted((VERI_KOKU / "test" / "broken_large").glob("*.png"))[0]
maske_yol = VERI_KOKU / "ground_truth" / "broken_large" / f"{kusurlu_yol.stem}_mask.png"

print("\nSeçilen örnekler:")
print("Sağlam :", saglam_yol)
print("Kusurlu:", kusurlu_yol)
print("Maske  :", maske_yol)

# ----- 3) Oku ve matplotlib için hazırla -----
saglam = cv2.cvtColor(cv2.imread(str(saglam_yol)), cv2.COLOR_BGR2RGB)
kusurlu = cv2.cvtColor(cv2.imread(str(kusurlu_yol)), cv2.COLOR_BGR2RGB)
maske = cv2.imread(str(maske_yol), cv2.IMREAD_GRAYSCALE)

print("\nGörüntü boyutu:", saglam.shape)
print("Maske boyutu  :", maske.shape, "| içindeki benzersiz değerler:", np.unique(maske))

# ----- 4) Kusuru görüntünün üstünde kırmızıyla işaretle -----
isaretli = kusurlu.copy()
isaretli[maske > 0] = (255, 0, 0)

# ----- 5) Dördünü yan yana çiz -----
fig, eksenler = plt.subplots(1, 4, figsize=(16, 5))
basliklar = ["train/good (sağlam)", "test/broken_large (kusurlu)",
             "ground_truth (maske)", "kusur işaretli"]
gorseller = [saglam, kusurlu, maske, isaretli]

for eksen, baslik, gorsel in zip(eksenler, basliklar, gorseller):
    if gorsel.ndim == 2:
        eksen.imshow(gorsel, cmap="gray")
    else:
        eksen.imshow(gorsel)
    eksen.set_title(baslik)
    eksen.axis("off")

plt.tight_layout()
plt.show()