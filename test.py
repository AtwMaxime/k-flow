import torch
from data.loader_wavelet import WaveletMultiScaleDataset
from utils.tokenizer import WaveletTokenizer
import torch.nn.functional as F

# Charger dataset
dataset = WaveletMultiScaleDataset("data/celeba_hq_256", wavelet="haar", levels=4)
sample = dataset[0]



# Charger config depuis ton checkpoint
ckpt = torch.load("outputs/checkpoints/kflow_ll_step40000.pt", map_location="cpu")
tokenizer_cfg = ckpt["tokenizer_cfg"]
tokenizer = WaveletTokenizer(
    patch_dims=tokenizer_cfg["patch_dims"],
    token_dim=tokenizer_cfg["token_dim"],
    k=tokenizer_cfg["k_patch"]
)
tokenizer.load_state_dict(ckpt["tokenizer_state_dict"])
tokenizer.eval()

# Encoder + decoder (sans modèle)
with torch.no_grad():
    coeffs = {lvl: {band: t for band, t in bands.items()} for lvl, bands in sample.items()}
    tokens = tokenizer(coeffs)
    coeffs_recon = tokenizer.unpatchify(tokens, ckpt["coeff_shapes"])

# Reconstruction dans l'espace wavelet
recon = dataset.reconstruct(coeffs_recon)
original = dataset.reconstruct(sample)

# Évaluer l’erreur de reconstruction
loss = 0.
for lvl in sample:
    for band in sample[lvl]:
        x = sample[lvl][band]
        y = coeffs_recon[lvl][band]
        loss += F.mse_loss(y, x)
print(f"Reconstruction MSE: {loss.item():.6f}")

import matplotlib.pyplot as plt
import torchvision.transforms.functional as TF

# Convertir les tensors en images PIL
original_img = TF.to_pil_image(original)
recon_img = TF.to_pil_image(recon.clamp(0, 1))  # clamp au cas où

# Affichage côte à côte
plt.figure(figsize=(8, 4))
plt.subplot(1, 2, 1)
plt.imshow(original_img)
plt.title("Original")
plt.axis("off")

plt.subplot(1, 2, 2)
plt.imshow(recon_img)
plt.title("Reconstructed")
plt.axis("off")

plt.tight_layout()
plt.show()