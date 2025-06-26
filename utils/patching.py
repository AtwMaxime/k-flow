import torch
import torch.nn.functional as F
from typing import Dict, List
import sys
sys.path.append(".")


def patchify_wavelet(coeffs: Dict[int, Dict[str, torch.Tensor]], k: int) -> Dict[int, torch.Tensor]:
    """
    Patchifies LL and HF bands into k x k = k^2 patches per level.
    Automatically handles a variable number of levels.
    Returns a dict of tensors: {level: (k^2, patch_dim)}
    """
    patches_by_level = {}

    for level in sorted(coeffs.keys()):
        bands = coeffs[level]
        patches = []

        if level == 0:
            x = bands["LL"]  # (3, H, W)
        else:
            x = torch.cat([bands["LH"], bands["HL"], bands["HH"]], dim=0)  # (9, H, W)

        C, H, W = x.shape
        patch_H = H // k
        patch_W = W // k
        # x = x[:, :patch_H * k, :patch_W * k]  # crop to fit

        for i in range(k):
            for j in range(k):
                patch = x[:, i * patch_H:(i + 1) * patch_H, j * patch_W:(j + 1) * patch_W]
                patches.append(patch.flatten())

        patches_by_level[level] = torch.stack(patches, dim=0)  # (k^2, patch_dim)

    return patches_by_level


def unpatchify_wavelet(patches_by_level: Dict[int, torch.Tensor], coeff_shapes: Dict[int, List[int]], k: int) -> Dict[int, Dict[str, torch.Tensor]]:
    """
    Reverses patchify_wavelet. Rebuilds coeffs dictionary with the same structure.
    coeff_shapes gives the expected shapes for each level.
    """
    reconstructed = {}

    for level in sorted(coeff_shapes.keys()):
        patches = patches_by_level[level]
        C, H, W = coeff_shapes[level]
        patch_H = H // k
        patch_W = W // k
        num_patches = k * k

        band_tensor = torch.zeros((C, H, W), dtype=patches.dtype, device=patches.device)
        ptr = 0
        for i in range(k):
            for j in range(k):
                patch = patches[ptr].view(C, patch_H, patch_W)
                band_tensor[:, i * patch_H:(i + 1) * patch_H, j * patch_W:(j + 1) * patch_W] = patch
                ptr += 1

        if level == 0:
            reconstructed[0] = {"LL": band_tensor}
        else:
            reconstructed[level] = {
                "LH": band_tensor[0:3],
                "HL": band_tensor[3:6],
                "HH": band_tensor[6:9]
            }

    return reconstructed



# import torch
# import sys
# sys.path.append(".") 
# from data.loader_wavelet import WaveletMultiScaleDataset
# import matplotlib.pyplot as plt
# import torchvision.transforms.functional as TF


# dataset = WaveletMultiScaleDataset("data/celeba_hq_256", wavelet="haar", levels=4)
# coeffs = dataset[0]

# original_img = dataset.reconstruct(coeffs, wavelet="haar")

# coeff_shapes = {}
# for lvl, bands in coeffs.items():
#     if lvl == 0:
#         coeff_shapes[lvl] = list(bands["LL"].shape)
#     else:
#         coeff_shapes[lvl] = list(torch.cat([bands["LH"], bands["HL"], bands["HH"]], dim=0).shape)

# k = 8
# patches_by_level = patchify_wavelet(coeffs, k)
# print(patches_by_level.keys())
# print(patches_by_level[0].shape)
# print(patches_by_level[1].shape)    
# print(patches_by_level[2].shape)
# print(patches_by_level[3].shape)
# print(patches_by_level[4].shape)
# reconstructed_coeffs = unpatchify_wavelet(patches_by_level, coeff_shapes, k)
# recon_img = dataset.reconstruct(reconstructed_coeffs, wavelet="haar")

# fig, axes = plt.subplots(1, 2, figsize=(10, 5))
# axes[0].imshow(TF.to_pil_image(original_img))
# axes[0].set_title("Original Image")
# axes[1].imshow(TF.to_pil_image(recon_img))
# axes[1].set_title("After Patchify/Unpatchify")
# for ax in axes: ax.axis("off")
# plt.tight_layout(); plt.show()

# import torch
# import torch.nn as nn

