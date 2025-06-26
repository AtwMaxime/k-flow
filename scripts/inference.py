import sys
sys.path.append(".")
import torch
from torchdiffeq import odeint
import math
import matplotlib.pyplot as plt
import torchvision.transforms.functional as TF

from data.loader_wavelet import WaveletMultiScaleDataset
from utils.tokenizer import WaveletTokenizer
from models.dit import DiTForKFlow

# --- Config ---
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
data_path = "data/celeba_hq_256"
checkpoint_path = "outputs/checkpoints/kflow_ll_step69000.pt"
epsilon = 0.01
max_level = 4
k_patch = 8
token_dim = 512

# --- Load Dataset ---
dataset = WaveletMultiScaleDataset(data_path, wavelet="haar", levels=max_level)
sample_coeffs = dataset[0]


# --- Recover Tokenizer Config ---
patch_dims = {}
coeff_shapes = {}
for lvl, bands in sample_coeffs.items():
    if lvl == 0:
        shape = list(bands["LL"].shape)
    else:
        shape = list(torch.cat([bands["LH"], bands["HL"], bands["HH"]], dim=0).shape)
    patch_dims[lvl] = shape[0] * (shape[1] // k_patch) * (shape[2] // k_patch)
    coeff_shapes[lvl] = shape

# --- Load Tokenizer and Model ---
tokenizer = WaveletTokenizer(patch_dims, token_dim, k_patch).to(device)
model = DiTForKFlow(tokenizer=tokenizer, token_dim=token_dim).to(device)

checkpoint = torch.load(checkpoint_path, map_location=device)
model.load_state_dict(checkpoint["model_state_dict"])
tokenizer.load_state_dict(checkpoint["tokenizer_state_dict"])
model.eval()
tokenizer.eval()

# --- Generate Initial Noise ---
with torch.no_grad():
    coeffs_cuda = {lvl: {band: t.to(device) for band, t in bands.items()} for lvl, bands in sample_coeffs.items()}
    x0 = tokenizer(coeffs_cuda)
    x1 = torch.randn_like(x0)

    # Use only tokens up to level 0
    level = 0
    num_tokens = (level + 1) * k_patch ** 2
    x1_level = x1[:num_tokens]

    def model_wrapper(k, x_flat):
        k_val = k.item()
        B = 1
        x = x_flat.unsqueeze(0)  # (1, N, D)
        out = model(x, k_val, True)  # (1, N, D)
        return out.squeeze(0)        # (N, D)

    # Integrate from k = 0 to just before 1
    t_span = torch.arange(0, 1, epsilon).to(device)
    traj = odeint(model_wrapper, x1_level, t_span, method="rk4")
    x_pred = traj[-1]

    # Reconstruct full token vector by appending noise
    tail_tokens = x1[num_tokens:]
    x_full = torch.cat([x_pred, tail_tokens], dim=0)

    # Decode and reconstruct image
    coeffs_recon = tokenizer.unpatchify(x_full, coeff_shapes)
    coeffs_cpu = {lvl: {band: tensor.cpu() for band, tensor in bands.items()} for lvl, bands in coeffs_recon.items()}
    print(coeffs_cpu.keys())
    img = dataset.reconstruct({0: coeffs_cpu[0]})

# --- Display Result ---
plt.imshow(TF.to_pil_image(img))
plt.title("Sampled Image (k ∈ [0, 1[)")
plt.axis("off")
plt.tight_layout()
plt.show()
