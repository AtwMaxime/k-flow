import sys
import os
sys.path.append(".")

import torch
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader
import math
from tqdm import tqdm
import matplotlib.pyplot as plt
import torchvision.transforms.functional as TF
import torchvision.utils as vutils


from data.loader_wavelet import WaveletMultiScaleDataset
from utils.tokenizer import WaveletTokenizer

# --- Config ---
batch_size = 16
max_level = 4
k_patch = 8
token_dim = 256
num_steps = 5000
lr = 1e-4
os.makedirs("outputs/samples", exist_ok=True)
os.makedirs("checkpoints", exist_ok=True)

# --- Dataset & Dataloader ---
dataset = WaveletMultiScaleDataset("data/celeba_hq_256", wavelet="haar", levels=max_level)
dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

# --- Precompute patch dims ---
sample = dataset[0]
patch_dims = {}
coeff_shapes = {}

for lvl, bands in sample.items():
    if lvl == 0:
        shape = list(bands["LL"].shape)
    else:
        shape = list(torch.cat([bands["LH"], bands["HL"], bands["HH"]], dim=0).shape)
    patch_dims[lvl] = shape[0] * (shape[1] // k_patch) * (shape[2] // k_patch)
    coeff_shapes[lvl] = shape

# --- Tokenizer ---
tokenizer = WaveletTokenizer(patch_dims, token_dim, k_patch).cuda()
optimizer = optim.AdamW(tokenizer.parameters(), lr=lr)

# --- Loss Logging ---
loss_log = []

# --- Training Loop ---
for step in tqdm(range(num_steps)):
    batch = next(iter(dataloader))
    batch = {lvl: {b: t.cuda() for b, t in bands.items()} for lvl, bands in batch.items()}

    loss = 0.
    for b in range(batch_size):
        coeffs = {lvl: {band: batch[lvl][band][b] for band in batch[lvl]} for lvl in batch}

        tokens = tokenizer(coeffs)
        coeffs_rec = tokenizer.unpatchify(tokens, coeff_shapes)

        for lvl in coeffs:
            for band in coeffs[lvl]:
                pred = coeffs_rec[lvl][band]
                target = coeffs[lvl][band]
                loss += F.mse_loss(pred, target)

    loss = loss / batch_size
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    if step % 100 == 0:
        print(f"Step {step} | Tokenizer Recon Loss: {loss.item():.4f}")
        loss_log.append(loss.item())

        plt.figure(figsize=(8, 5))
        plt.plot(loss_log, label="Tokenizer Loss")
        plt.xlabel("Checkpoint Index (×100 steps)")
        plt.ylabel("Loss")
        plt.title("Tokenizer Reconstruction Loss")
        plt.legend()
        plt.grid(True)
        plt.tight_layout()
        plt.savefig("tokenizer_loss.png")
        plt.close()


    if step % 1000 == 0:
        recon_images = []
        real_images = []

        for b in range(batch_size):
            coeffs = {lvl: {band: batch[lvl][band][b] for band in batch[lvl]} for lvl in batch}
            tokens = tokenizer(coeffs)
            coeffs_final = tokenizer.unpatchify(tokens, coeff_shapes)
            for lvl in coeffs_final:
                for band in coeffs_final[lvl]:
                    coeffs_final[lvl][band] = coeffs_final[lvl][band].detach().cpu()

            recon_tokenized = dataset.reconstruct(coeffs_final, wavelet="haar")
            recon_images.append(recon_tokenized)

            for lvl in coeffs:
                for band in coeffs[lvl]:
                    coeffs[lvl][band] = coeffs[lvl][band].detach().cpu()
            original = dataset.reconstruct(coeffs, wavelet="haar")
            real_images.append(original)

        recon_grid = vutils.make_grid(torch.stack(recon_images), nrow=batch_size, normalize=True)
        real_grid = vutils.make_grid(torch.stack(real_images), nrow=batch_size, normalize=True)
        TF.to_pil_image(recon_grid).save(f"outputs/samples/recon_grid_step_{step}.png")
        TF.to_pil_image(real_grid).save(f"outputs/samples/original_grid_step_{step}.png")

        # Save checkpoint
        torch.save({
            'tokenizer_state_dict': tokenizer.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'step': step,
            'loss_log': loss_log,
            'tokenizer_cfg': {
                'patch_dims': tokenizer.patch_dims,
                'token_dim': tokenizer.token_dim,
                'k_patch': tokenizer.k
            }
        }, f"outputs/checkpoints/tokenizer_step_{step}.pt")