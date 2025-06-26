import torch
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader
import math
from tqdm import tqdm
import sys
sys.path.append(".")
import matplotlib.pyplot as plt

from data.loader_wavelet import WaveletMultiScaleDataset
from utils.tokenizer import WaveletTokenizer
from models.dit import DiTForKFlow
from kflow.kflow_method import KFlowMethod
from utils.derivative import finite_diff_wavelet

# def mu_prime(t):
#     return math.pi * math.sin(math.pi * t)

def mu_prime(t):
    return 1


# --- Config ---
batch_size = 32
max_level = 4
k_patch = 8
token_dim = 512
num_steps = 1000
lr = 1e-4
wd = 1e-4

# --- Dataset & Dataloader ---
dataset = WaveletMultiScaleDataset("data/celeba_hq_256", wavelet="haar", levels=max_level)
dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

# --- Precompute shapes & patch dims ---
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

# --- Models ---
tokenizer = WaveletTokenizer(patch_dims, token_dim, k_patch).cuda()
model = DiTForKFlow(tokenizer=tokenizer, token_dim=token_dim).cuda()
kflow = KFlowMethod(derivative_function=finite_diff_wavelet,mu_prime=mu_prime)

optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)

# --- Loss Tracking ---
loss_log = []

# --- Training Loop ---
from pprint import pprint
for step in tqdm(range(num_steps)):
    k = torch.rand(1).item() * (max_level + 1)  # random k in [0, L)

    batch = next(iter(dataloader))
    # batch is dict[level][band] = (B, C, H, W)
    batch = {lvl: {b: t.cuda() for b, t in bands.items()} for lvl, bands in batch.items()}

    loss = 0.
    for b in range(batch_size):
        coeffs = {lvl: {band: batch[lvl][band][b] for band in batch[lvl]} for lvl in batch}

        # Generate shared noise_dict
        noise_dict = {
            lvl: {band: torch.randn_like(coeffs[lvl][band]) for band in coeffs[lvl]}
            for lvl in coeffs
        }

        # print(f"[k={k:.2f}] Shapes for Sample {b}:")
        # for lvl in coeffs:
        #     for band in coeffs[lvl]:
        #         print(f"  coeffs[{lvl}][{band}]:", coeffs[lvl][band].shape)
        #         print(f"  noise_dict[{lvl}][{band}]:", noise_dict[lvl][band].shape)

        # Apply k-mask using shared noise
        masked_coeffs = WaveletMultiScaleDataset.apply_k_mask(coeffs, k, noise_dict=noise_dict)

        # Compute target dphi using same noise
        dphi = kflow.compute_rhs_eq11(coeffs, k, noise_dict=noise_dict)
        #dphi = kflow.compute_dphi_dk(coeffs, k, eps=1e-3, noise_dict=noise_dict)

        # Predict velocity field using masked input
        v_hat = model(masked_coeffs, k,False)
        # print(f"Step {step}, Sample {b}, k = {k:.2f}, v_hat shape = {v_hat.shape}")

        # Tokenize full noise_dict for the missing tail tokens
        full_tokens = tokenizer({lvl: {b: noise_dict[lvl][b] for b in noise_dict[lvl]} for lvl in noise_dict})

        # Combine predicted + known noise tokens to complete full token vector
        num_total_tokens = (max_level + 1) * k_patch ** 2
        v_hat_full = torch.cat([v_hat, full_tokens[v_hat.shape[0]:]], dim=0)

        # Reconstruct predicted coeffs
        coeffs_pred = tokenizer.unpatchify(v_hat_full, coeff_shapes)


        # print(f"  v_hat_full shape: {v_hat_full.shape}")
        # print("  coeffs_pred bands and shapes:")
        # for lvl in coeffs_pred:
        #     for band in coeffs_pred[lvl]:
        #         print(f"coeffs_pred[{lvl}][{band}]:", coeffs_pred[lvl][band].shape)

        # Reconstruct predicted coeffs
        coeffs_pred = tokenizer.unpatchify(v_hat_full, coeff_shapes)

        # print("  dphi nonzero bands:")
        # for lvl in dphi:
        #     for band in dphi[lvl]:
        #         if torch.any(dphi[lvl][band]):
        #             print(f"    dphi[{lvl}][{band}]: {dphi[lvl][band].shape}, max={dphi[lvl][band].abs().max().item():.4f}")


        for lvl in dphi:
            for band in dphi[lvl]:
                loss += F.mse_loss(coeffs_pred[lvl][band], dphi[lvl][band])

    loss = loss / batch_size
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
    loss_log.append(loss.item())

    if step % 100 == 0:
        print(f"Step {step} | Loss: {loss.item():.4f}")

        # Plot loss curve
        plt.figure()
        plt.plot(loss_log, label="Loss")
        plt.xlabel("Checkpoint Index (×100 steps)")
        plt.ylabel("Loss")
        plt.title("Training Loss over Time")
        plt.legend()
        plt.grid(True)
        plt.tight_layout()
        plt.savefig("outputs/loss_curve.png")
        plt.close()