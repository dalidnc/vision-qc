"""MVTec AD icin PyTorch veri hatti. Gun 3."""

from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset
from torchvision.transforms import v2


class MVTecTrainDataset(Dataset):
    """train/good altindaki saglam goruntuleri modele hazirlar.

    Anomali tespiti kurgusu: egitimde sadece saglam ornekler var.
    Model 'normal'i ogrenecek, sapma kusuru ele verecek.
    """

    def __init__(self, root_dir="data/mvtec", category="bottle",
                 image_size=256, augment=False):
        self.image_size = image_size
        self.augment = augment

        # SADECE geometrik cesitleme: bottle ustten cekilmis ve dairesel,
        # her aci gecerli bir "normal". Renk/doku/sekil bozan augmentation
        # anomali tespitinde yasak: kusur uzayina girer.
        self.transform = v2.Compose([
            v2.RandomHorizontalFlip(p=0.5),
            v2.RandomVerticalFlip(p=0.5),
            v2.RandomRotation(degrees=180, fill=1.0,
                              interpolation=v2.InterpolationMode.BILINEAR),
        ])

        train_dir = Path(root_dir) / category / "train" / "good"
        self.image_paths = sorted(train_dir.glob("*.png"))
        if not self.image_paths:
            raise FileNotFoundError(
                f"Hic goruntu bulunamadi: {train_dir.resolve()}\n"
                "Ipucu: scripti proje kokunden calistir (vision-qc klasoru)."
            )

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        path = self.image_paths[idx]

        img = cv2.imread(str(path))                    # (900, 900, 3) BGR uint8
        if img is None:
            raise IOError(f"Goruntu okunamadi: {path}")

        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)     # BGR -> RGB
        img = cv2.resize(img, (self.image_size, self.image_size),
                         interpolation=cv2.INTER_AREA) # 900 -> 256
        img = img.astype(np.float32) / 255.0           # [0, 255] -> [0.0, 1.0]
        img = np.transpose(img, (2, 0, 1))             # (H, W, C) -> (C, H, W)

        tensor = torch.from_numpy(img)
        if self.augment:
            tensor = self.transform(tensor)
        return tensor


if __name__ == "__main__":
    dataset = MVTecTrainDataset()

    print(f"Ornek sayisi : {len(dataset)}")

    sample = dataset[0]
    print(f"Shape        : {tuple(sample.shape)}")
    print(f"Dtype        : {sample.dtype}")
    print(f"Min / Max    : {sample.min():.3f} / {sample.max():.3f}")