"""DataLoader denemesi: veri hattindan batch cekme. Gun 3."""

from torch.utils.data import DataLoader

from dataset import MVTecTrainDataset

if __name__ == "__main__":
    dataset = MVTecTrainDataset()

    loader = DataLoader(
        dataset,
        batch_size=16,   # her seferde 16 goruntu
        shuffle=True,    # her turda (epoch) sirayi karistir
        num_workers=0,   # yukleme ana processte yapilsin (Windows icin en sorunsuz baslangic)
    )

    print(f"Ornek sayisi : {len(dataset)}")
    print(f"Batch sayisi : {len(loader)}")
    print()

    for i, batch in enumerate(loader):
        print(f"Batch {i:2d} -> shape {tuple(batch.shape)}, "
              f"min {batch.min():.3f}, max {batch.max():.3f}")