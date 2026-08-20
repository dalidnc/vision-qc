import time
import torch

boyut = 4000
a = torch.rand(boyut, boyut)
b = torch.rand(boyut, boyut)

# CPU ölçümü
t0 = time.perf_counter()
c = a @ b
t1 = time.perf_counter()
print(f"CPU  ({boyut}x{boyut} matris çarpımı): {t1 - t0:.4f} saniye")

# Veriyi GPU belleğine taşı
a_gpu = a.to("cuda")
b_gpu = b.to("cuda")

# Isınma turu: ilk CUDA çağrısı başlatma maliyeti içerir, ölçüme katmayız
_ = a_gpu @ b_gpu
torch.cuda.synchronize()

# GPU ölçümü
t0 = time.perf_counter()
c_gpu = a_gpu @ b_gpu
torch.cuda.synchronize()
t1 = time.perf_counter()
print(f"GPU  ({boyut}x{boyut} matris çarpımı): {t1 - t0:.4f} saniye")