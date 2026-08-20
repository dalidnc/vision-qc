import numpy as np
import cv2

# 1) Bos bir tuval olustur: 300 satir (yukseklik) x 400 sutun (genislik) x 3 renk kanali.
#    uint8 = her kanal 0-255 arasi bir byte. Baslangicta hepsi 0, yani simsiyah.
img = np.zeros((300, 400, 3), dtype=np.uint8)

# 2) Matrisin icine "cizim" yap. Cizim demek, o bolgedeki sayilari degistirmek demek.
img[:] = (40, 40, 40)                                                  # tum pikselleri koyu gri yap
cv2.rectangle(img, (50, 50), (200, 150), (0, 200, 0), thickness=3)     # yesil cerceveli dikdortgen
cv2.circle(img, (300, 100), 40, (0, 0, 255), thickness=-1)             # ici dolu KIRMIZI daire (dikkat: 0,0,255)
cv2.putText(img, "vision-qc: Gun 1", (50, 230),
            cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)         # beyaz yazi

# 3) Matrisi diske PNG dosyasi olarak kaydet
cv2.imwrite("data/test_image.png", img)

# 4) Ayni dosyayi diskten geri oku
loaded = cv2.imread("data/test_image.png")
if loaded is None:
    raise SystemExit("Goruntu okunamadi! Dosya yolu yanlis ya da dosya yok.")

print("Okunan nesnenin tipi          :", type(loaded))
print("Boyutlar (yukseklik, gen, kanal):", loaded.shape)
print("Sol ust pikselin degeri (B,G,R) :", loaded[0, 0])

# 5) Ekranda goster. Pencere seciliyken herhangi bir tusa basinca kapanir.
cv2.imshow("Ilk goruntumuz", loaded)
cv2.waitKey(0)
cv2.destroyAllWindows()