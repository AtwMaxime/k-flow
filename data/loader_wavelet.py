import os
import torch
from torch.utils.data import Dataset
from PIL import Image
import pywt
from torchvision import transforms
from typing import List, Dict
import sys
sys.path.append(".")

class WaveletMultiScaleDataset(Dataset):
    def __init__(self, root_dir: str, wavelet: str = "haar", levels: int = 4):
        self.root_dir = root_dir
        self.image_paths = [os.path.join(root_dir, f) for f in os.listdir(root_dir) if f.endswith(".jpg")]
        self.wavelet = wavelet
        self.levels = levels
        self.to_tensor = transforms.ToTensor()
        self.resize = transforms.Resize((256, 256))

    def __len__(self):
        return len(self.image_paths)

    def _decompose(self, img: torch.Tensor) -> Dict[int, Dict[str, torch.Tensor]]:
        coeffs = {}
        current = img  # (C, H, W)
        HF_bands = []

        for _ in range(self.levels):
            LL, LH, HL, HH = [], [], [], []
            for c in current:
                ll, (lh, hl, hh) = pywt.dwt2(c.numpy(), "haar")
                LL.append(torch.from_numpy(ll))
                LH.append(torch.from_numpy(lh))
                HL.append(torch.from_numpy(hl))
                HH.append(torch.from_numpy(hh))
            current = torch.stack(LL)
            HF_bands.append({"LH": torch.stack(LH), "HL": torch.stack(HL), "HH": torch.stack(HH)})

        coeffs[0] = {"LL": current}  # LL at the smallest resolution (e.g. 16x16)
        for i, hf in enumerate(reversed(HF_bands)):
            coeffs[i + 1] = hf  # level 1 to 4 are HF bands from finest to coarsest

        return coeffs

    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        img = Image.open(img_path).convert("RGB")
        img = self.resize(img)
        img_tensor = self.to_tensor(img)
        coeffs = self._decompose(img_tensor)
        return coeffs

    @staticmethod
    def apply_k_mask(coeffs, s: float, noise_std=1.0, noise_dict=None):
        import math

        # def mu(t):
        #     return 1 - math.cos(math.pi * t)
        def mu(t):
            return t

        level_interp = int(s)
        t = s - level_interp
        masked_coeffs = {}

        for level, bands in coeffs.items():
            masked = {}

            for band_name in bands:
                real = bands[band_name]
                noise = (noise_dict[level][band_name] if noise_dict and level in noise_dict and band_name in noise_dict[level]
                        else torch.randn_like(real) * noise_std)

                if level == 0 and level_interp == 0:
                    # k in [0, 1) → interpolate LL
                    if s < 1:
                        masked["LL"] = mu(t) * real + (1 - mu(t)) * noise
                    else:
                        masked["LL"] = real

                elif level == 0:
                    masked["LL"] = real

                elif level < level_interp:
                    masked[band_name] = real

                elif level == level_interp:
                    masked[band_name] = mu(t) * real + (1 - mu(t)) * noise

                else:
                    masked[band_name] = noise

            masked_coeffs[level] = masked

        return masked_coeffs

        
    

    @staticmethod
    def reconstruct(coeffs: Dict[int, Dict[str, torch.Tensor]], wavelet: str = "haar") -> torch.Tensor:
        levels = sorted(coeffs.keys())
        current = coeffs[0]["LL"]

        for level in levels[1:]:
            LH = coeffs[level]["LH"]
            HL = coeffs[level]["HL"]
            HH = coeffs[level]["HH"]
            LL = current

            recon = []
            for i in range(LL.shape[0]):
                rec = pywt.idwt2((LL[i].numpy(), (LH[i].numpy(), HL[i].numpy(), HH[i].numpy())), wavelet, mode="periodization")
                recon.append(torch.from_numpy(rec))
            current = torch.stack(recon)

        return current.clamp(0, 1)

# import torch
# import matplotlib.pyplot as plt
# import torchvision.transforms.functional as TF
# import pywt
# from torch.utils.data import Dataset

# # Load the dataset
# dataset = WaveletMultiScaleDataset(root_dir="data/celeba_hq_256", wavelet="haar", levels=4)
# coeffs = dataset[0]  # first image

# print(dataset[0].keys())
# print(dataset[0][0].keys())
# print(dataset[0][1].keys())
# print(dataset[0][2].keys())
# print(dataset[0][3].keys())
# print(dataset[0][4].keys())
# print(dataset[0][4]["HH"].shape)
# print(dataset[0][3]["HH"].shape)
# print(dataset[0][2]["HH"].shape)
# print(dataset[0][1]["HH"].shape)
# print(dataset[0][0]["LL"].shape)


# import matplotlib.pyplot as plt
# import torchvision.transforms.functional as TF

# # Load dataset
# dataset = WaveletMultiScaleDataset(root_dir="data/celeba_hq_256", wavelet="haar", levels=4)

# # Get original coefficients
# coeffs = dataset[0]

# # Values of k to test
# k_values = [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5 , 3.9, 4.0]

# # Create subplots
# fig, axes = plt.subplots(1, len(k_values) + 1, figsize=(15, 4))

# # Reconstruct and plot the full image (unmasked)
# recon_full = dataset.reconstruct(coeffs, wavelet="haar")
# axes[0].imshow(TF.to_pil_image(recon_full))
# axes[0].set_title("Original")
# axes[0].axis("off")

# # Reconstruct and plot masked versions
# for i, k in enumerate(k_values):
#     masked = dataset.apply_k_mask(coeffs, k)
#     recon = dataset.reconstruct(masked, wavelet="haar")
#     axes[i + 1].imshow(TF.to_pil_image(recon))
#     axes[i + 1].set_title(f"k = {k}")
#     axes[i + 1].axis("off")

# plt.tight_layout()
# plt.show()