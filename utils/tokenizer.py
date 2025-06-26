import torch
import torch.nn as nn
from typing import Dict, List
import sys
sys.path.append(".")

class WaveletTokenizer(nn.Module):
    def __init__(self, patch_dims: Dict[int, int], token_dim: int, k: int):
        super().__init__()
        self.k = k
        self.token_dim = token_dim
        self.patch_dims = patch_dims

        self.projections = nn.ModuleDict({
            str(level): nn.Linear(dim, token_dim)
            for level, dim in patch_dims.items()
        })

        self.reverse_projections = nn.ModuleDict({
            str(level): nn.Linear(token_dim, dim)
            for level, dim in patch_dims.items()
        })

    def patchify(self, coeffs: Dict[int, Dict[str, torch.Tensor]]) -> Dict[int, torch.Tensor]:
        patches_by_level = {}

        for level in sorted(coeffs.keys()):
            bands = coeffs[level]
            patches = []

            if level == 0:
                x = bands["LL"]  # (3, H, W)
            else:
                x = torch.cat([bands["LH"], bands["HL"], bands["HH"]], dim=0)  # (9, H, W)

            C, H, W = x.shape
            patch_H = H // self.k
            patch_W = W // self.k

            for i in range(self.k):
                for j in range(self.k):
                    patch = x[:, i * patch_H:(i + 1) * patch_H, j * patch_W:(j + 1) * patch_W]
                    patches.append(patch.flatten())

            patches_by_level[level] = torch.stack(patches, dim=0)  # (k^2, patch_dim)

        return patches_by_level

    def unpatchify(self, tokens: torch.Tensor, coeff_shapes: Dict[int, List[int]]) -> Dict[int, Dict[str, torch.Tensor]]:
        reconstructed = {}
        ptr = 0

        for level in sorted(self.patch_dims.keys()):
            C, H, W = coeff_shapes[level]
            patch_H = H // self.k
            patch_W = W // self.k
            num_patches = self.k * self.k

            token_slice = tokens[ptr:ptr + num_patches]  # (k^2, token_dim)
            patches = self.reverse_projections[str(level)](token_slice)  # (k^2, patch_dim)

            band_tensor = torch.zeros((C, H, W), dtype=patches.dtype, device=patches.device)
            p = 0
            for i in range(self.k):
                for j in range(self.k):
                    patch = patches[p].view(C, patch_H, patch_W)
                    band_tensor[:, i * patch_H:(i + 1) * patch_H, j * patch_W:(j + 1) * patch_W] = patch
                    p += 1

            if level == 0:
                reconstructed[0] = {"LL": band_tensor}
            else:
                reconstructed[level] = {
                    "LH": band_tensor[0:3],
                    "HL": band_tensor[3:6],
                    "HH": band_tensor[6:9]
                }

            ptr += num_patches

        return reconstructed

    def forward(self, coeffs: Dict[int, Dict[str, torch.Tensor]]) -> torch.Tensor:
        patches_by_level = self.patchify(coeffs)
        projected = []
        for level, patches in patches_by_level.items():
            proj = self.projections[str(level)]
            projected.append(proj(patches))
        return torch.cat(projected, dim=0)  # (S × k^2, token_dim)


# import sys
# sys.path.append(".")
# import torch
# import torch.nn.functional as F
# from data.loader_wavelet import WaveletMultiScaleDataset
# from utils.patching import patchify_wavelet, unpatchify_wavelet
# import matplotlib.pyplot as plt
# import torchvision.transforms.functional as TF

# # Load dataset and first example
# dataset = WaveletMultiScaleDataset("data/celeba_hq_256", wavelet="haar", levels=4)
# coeffs = dataset[0]
# original_img = dataset.reconstruct(coeffs, wavelet="haar")

# # Config
# k = 8
# token_dim = 512u_
# for lvl, bands in coeffs.items():
#     if lvl == 0:
#         shape = list(bands["LL"].shape)
#     else:
#         shape = list(torch.cat([bands["LH"], bands["HL"], bands["HH"]], dim=0).shape)
#     patch_dims[lvl] = shape[0] * (shape[1] // k) * (shape[2] // k)
#     coeff_shapes[lvl] = shape

# # Patchify-only reconstruction
# patches_by_level = patchify_wavelet(coeffs, k)
# coeffs_patch_only = unpatchify_wavelet(patches_by_level, coeff_shapes, k)
# recon_patch_only = dataset.reconstruct(coeffs_patch_only, wavelet="haar")

# print(patches_by_level.keys())
# print(patches_by_level[0].shape)
# print(patches_by_level[1].shape)    
# print(patches_by_level[2].shape)
# print(patches_by_level[3].shape)
# print(patches_by_level[4].shape)

# # Tokenizer pretraining
# tokenizer = WaveletTokenizer(patch_dims, token_dim, k)
# optimizer = torch.optim.Adam(tokenizer.parameters(), lr=1e-3)

# for step in range(1000):  # small test loop
#     tokens = tokenizer(coeffs)
#     coeffs_pred = tokenizer.unpatchify(tokens, coeff_shapes)
#     loss = 0.
#     for lvl in coeffs:
#         for band in coeffs[lvl]:
#             pred = coeffs_pred[lvl][band]
#             target = coeffs[lvl][band]
#             loss += F.mse_loss(pred, target)
#     optimizer.zero_grad()
#     loss.backward()
#     optimizer.step()

# # Final reconstruction after training
# tokens = tokenizer(coeffs)

# print(tokens.shape)

# coeffs_final = tokenizer.unpatchify(tokens, coeff_shapes)
# for lvl in coeffs_final:
#     for band in coeffs_final[lvl]:
#         coeffs_final[lvl][band] = coeffs_final[lvl][band].detach()
# recon_tokenized = dataset.reconstruct(coeffs_final, wavelet="haar")

# # Plot all
# plt.close()
# fig, axes = plt.subplots(1, 3, figsize=(15, 5))
# axes[0].imshow(TF.to_pil_image(original_img))
# axes[0].set_title("Original Image")
# axes[1].imshow(TF.to_pil_image(recon_patch_only))
# axes[1].set_title("Patchify/Unpatchify Only")
# axes[2].imshow(TF.to_pil_image(recon_tokenized))
# axes[2].set_title("Tokenized + Untokenized (Trained)")
# for ax in axes:
#     ax.axis("off")
# plt.tight_layout()
# plt.show()