import torch
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader
import math
import random
from tqdm import tqdm
import sys
sys.path.append(".")
import matplotlib.pyplot as plt
from torchdiffeq import odeint 

from data.loader_wavelet import WaveletMultiScaleDataset
from utils.tokenizer import WaveletTokenizer
from models.dit import DiTForKFlow
from kflow.kflow_method import KFlowMethod
from utils.derivative import finite_diff_wavelet

from torchvision.utils import save_image
from torchvision import transforms
from torchcfm.conditional_flow_matching import ExactOptimalTransportConditionalFlowMatcher

# ============================================================================
# CONFIGURATION
# ============================================================================
BATCH_SIZE   = 32      # mini‑batch size
MAX_LEVEL    = 4       # deepest wavelet pyramid level
K_PATCH      = 8       # patch grid size (k×k)
TOKEN_DIM    = 256     # token embedding dimension
NUM_STEPS    = 100_000 # total optimisation iterations
LR           = 1e-4    # learning rate
WEIGHT_DECAY = 1e-4    # Adam‑W weight decay

EPSILON      = 1e-2    # ODE step size used during sample generation
SAMPLE_FREQ  = 1000    # how often (in steps) to generate samples
GRID_SAMPLES = 16      # how many images to put in a grid (must be square‑number for nice layout)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ============================================================================
# DATASET & DATALOADER
# ============================================================================
dataset   = WaveletMultiScaleDataset("data/celeba_hq_256", wavelet="haar", levels=MAX_LEVEL)
dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)

data_iter = iter(dataloader)  # persistent iterator ------------------------------------------------

# ============================================================================
# PRE‑COMPUTE SHAPE METADATA FOR THE TOKENIZER
# ============================================================================
sample      = dataset[0]
patch_dims  = {}
coeff_shapes = {}

for lvl, bands in sample.items():
    if lvl == 0:
        shape = list(bands["LL"].shape)
    else:
        shape = list(torch.cat([bands["LH"], bands["HL"], bands["HH"]], dim=0).shape)

    patch_dims[lvl]  = shape[0] * (shape[1] // K_PATCH) * (shape[2] // K_PATCH)
    coeff_shapes[lvl] = shape

# ============================================================================
# TOKENIZER (weights are frozen)
# ============================================================================
ckpt_tokenizer = torch.load("outputs/checkpoints/tokenizer_step_4000.pt", map_location=DEVICE)
cfg            = ckpt_tokenizer["tokenizer_cfg"]

tokenizer = WaveletTokenizer(
    patch_dims=cfg["patch_dims"],
    token_dim=cfg["token_dim"],
    k        =cfg["k_patch"],   # pass the value, but with the right arg name
).to(DEVICE)

tokenizer.load_state_dict(ckpt_tokenizer["tokenizer_state_dict"])
for p in tokenizer.parameters():
    p.requires_grad = False

# ============================================================================
# MODEL / OPTIMISER / LOSS UTILITIES
# ============================================================================
model   = DiTForKFlow(tokenizer=tokenizer, token_dim=TOKEN_DIM).to(DEVICE)
flow_fn = KFlowMethod(derivative_function=finite_diff_wavelet)  # handy but unused below for now
FM      = ExactOptimalTransportConditionalFlowMatcher(sigma=0.0)

optimizer = optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)

# ============================================================================
# LOGGING BUFFERS
# ============================================================================
loss_log       = []
grad_norm_log  = []

# ----------------------------------------------------------------------------
# Helper: sample one image via ODE integration of the learned velocity field
# ----------------------------------------------------------------------------
@torch.no_grad()
def generate_sample_grid(step: int, n_samples: int = GRID_SAMPLES) -> None:
    """Generate *n_samples* images, assemble them into a grid and save."""
    assert int(math.sqrt(n_samples)) ** 2 == n_samples, "n_samples should be a perfect square for a neat grid"

    imgs = []
    for _ in range(n_samples):
        # 1. pick a random coeff tensor (for shapes)
        coeffs_ref  = dataset[random.randrange(len(dataset))]
        coeffs_cuda = {lvl: {b: t.to(DEVICE) for b, t in bands.items()} for lvl, bands in coeffs_ref.items()}

        # 2. encode & push Gaussian noise
        x0 = tokenizer(coeffs_cuda)
        x1 = torch.randn_like(x0)

        level      = 0
        num_tokens = (level + 1) * (K_PATCH ** 2)
        x1_level   = x1[:num_tokens]

        # 3. integrate from k=0 to ~1 using chosen ODE method
        def model_wrapper(k, x_flat):
            return model(x_flat.unsqueeze(0), k.item(), True).squeeze(0)

        t_span = torch.arange(0, 1, EPSILON, device=DEVICE)
        traj   = odeint(model_wrapper, x1_level, t_span, method="rk4")  # change to "euler" if desired
        x_pred = traj[-1]

        # 4. reconstruct full token vector and decode to pixel space
        x_full        = torch.cat([x_pred, x1[num_tokens:]], dim=0)
        coeffs_recon  = tokenizer.unpatchify(x_full, coeff_shapes)
        img_tensor    = dataset.reconstruct({0: coeffs_recon[0]})  # (C,H,W) in [0,1]
        imgs.append(img_tensor.clamp(0, 1))

    # stack & save grid ------------------------------------------------------
    grid_tensor = torch.stack(imgs, dim=0)  # (N,C,H,W)
    nrow        = int(math.sqrt(n_samples))
    save_path   = f"outputs/samples/grid_step{step}.png"
    save_image(grid_tensor, save_path, nrow=nrow)
    print(f"[sample‑grid] saved grid at step {step} → {save_path}")

# ============================================================================
# TRAINING LOOP
# ============================================================================
for step in tqdm(range(NUM_STEPS)):
    # ---------------------------------------------------------------
    # 1. Uniformly sample a continuous level index k∈[0, MAX_LEVEL)
    # ---------------------------------------------------------------

    # sample k ∈ [0,1) — we only train the LL band for now
    k        = torch.rand(1).item()
    t_scalar = k - int(k)

    # ---------------------------------------------------------------
    # 2. Fetch next minibatch (persistent iterator)
    # ---------------------------------------------------------------
    try:
        batch = next(data_iter)
    except StopIteration:
        data_iter = iter(dataloader)
        batch = next(data_iter)

    # push to device
    batch = {lvl: {band: t.to(DEVICE) for band, t in bands.items()} for lvl, bands in batch.items()}

    # ---------------------------------------------------------------
    # 3. Build x_t and u_t for each sample in batch
    # ---------------------------------------------------------------
    cur_B = next(iter(batch[0].values())).size(0)
    x1_list, xt_list, ut_list = [], [], []
    for b in range(cur_B):
        coeffs_b = {lvl: {band: batch[lvl][band][b] for band in batch[lvl]} for lvl in batch}

        x0 = tokenizer(coeffs_b)                    # (N,D)
        x1 = torch.randn_like(x0)
        xt = t_scalar * x0 + (1 - t_scalar) * x1
        ut = x0 - x1

        x1_list.append(x1)
        xt_list.append(xt)
        ut_list.append(ut)

    xt_batch = torch.stack(xt_list, dim=0)          # (B,N,D)
    v_hat    = model(xt_batch, k, True)             # predict velocity

    num_tokens = (math.floor(k) + 1) * (K_PATCH ** 2)
    u_true     = torch.stack([ut[:num_tokens] for ut in ut_list], dim=0)

    loss = F.mse_loss(v_hat[:, :num_tokens], u_true)  # single mean (no extra /B)

    optimizer.zero_grad()
    loss.backward()

    grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
    optimizer.step()

    # ------------------------------------------------------------------
    # Logging
    # ------------------------------------------------------------------
    loss_log.append(loss.item())
    grad_norm_log.append(grad_norm.item())

    if step % 100 == 0:
        print(f"step {step:6d} | loss {loss.item():.4f} | ‖∇θ‖ {grad_norm:.2f}")

        # live plot (loss + grad‑norm) ---------------------------------
        fig, ax1 = plt.subplots()
        ax1.plot(loss_log, label="Loss")
        ax1.set_xlabel("Checkpoint Index (×100 steps)")
        ax1.set_ylabel("Loss")
        ax1.legend(loc="upper right")

        ax2 = ax1.twinx()
        ax2.plot(grad_norm_log, color="tab:red", label="Grad‑norm", alpha=0.5)
        ax2.set_ylabel("‖∇θ‖₂")
        ax2.legend(loc="upper left")

        plt.title("Training Loss & Gradient Norm over Time")
        plt.grid(True)
        plt.tight_layout()
        plt.savefig("outputs/loss_and_grad_curve.png")
        plt.close()

    # ------------------------------------------------------------------
    # Checkpointing & Sample generation
    # ------------------------------------------------------------------
    if step % SAMPLE_FREQ == 0:
        ckpt = {
            "model_state_dict"     : model.state_dict(),
            "optimizer_state_dict" : optimizer.state_dict(),
            "step"                 : step,
            "loss_log"             : loss_log,
            "grad_norm_log"        : grad_norm_log,
            "tokenizer_state_dict" : tokenizer.state_dict(),
            "tokenizer_cfg"        : {
                "patch_dims": tokenizer.patch_dims,
                "token_dim" : tokenizer.token_dim,
                "k_patch"   : tokenizer.k,
            },
            "coeff_shapes" : coeff_shapes,
        }
        ckpt_path = f"outputs/checkpoints/kflow_ll_step{step}.pt"
        torch.save(ckpt, ckpt_path)
        print(f"[ckpt] saved checkpoint → {ckpt_path}")

        # generate & save a single sample image -----------------------
        generate_sample_grid(step)
