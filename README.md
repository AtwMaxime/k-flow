# K-Flow in Wavelet Space

An adaptation of [Flow Along the K-Amplitude](https://arxiv.org/abs/2402.00914) (K-Flow) where the flow runs **across the scales of a multi-level Haar wavelet decomposition**, rather than across frequency amplitudes.

> Research prototype developed during my internship at Inria (2025). Work in progress.

## Idea

A 256×256 image (CelebA-HQ) is decomposed into 5 levels: the LL band at 16×16 (level 0) and 4 levels of high-frequency bands (LH, HL, HH).

The generation variable `k ∈ [0, 5)` moves through these levels:
- levels below `⌊k⌋` are clean (already generated),
- level `⌊k⌋` is interpolated between noise and data,
- levels above are pure noise.

A transformer predicts the velocity at the interpolated level, with target `μ'(t) · (ε − x)` (Eq. 11 of the K-Flow paper). Sampling integrates this ODE in `k` from coarse to fine.

![Multi-level wavelet decomposition](wavelet_multilevel_combined.png)

## Architecture

- **Wavelet tokenizer** ([`utils/tokenizer.py`](utils/tokenizer.py)): each level is split into an 8×8 patch grid and linearly projected to tokens, with a learned inverse projection. It is pre-trained as an autoencoder ([`scripts/train_tokenizer.py`](scripts/train_tokenizer.py)).
- **DiT** ([`models/dit.py`](models/dit.py)): 12 transformer blocks with additive `k` and position embeddings. It only processes the tokens of the levels up to the one being generated.
- **K-Flow objective** ([`kflow/kflow_method.py`](kflow/kflow_method.py)): masking across levels and an analytical velocity target. A finite-difference variant is in [`utils/derivative.py`](utils/derivative.py).

## Results so far

Tokenizer reconstructions after 4000 steps (top: original, bottom: reconstruction):

![Originals](outputs/samples/original_grid_step_4000.png)
![Reconstructions](outputs/samples/recon_grid_step_4000.png)

Tokenizer training loss: [`tokenizer_loss.png`](tokenizer_loss.png). Flow training loss: [`outputs/loss_curve.png`](outputs/loss_curve.png).

The tokenizer checkpoints (steps 0 to 6000) are included in [`checkpoints/`](checkpoints/). Flow model checkpoints are not included.

## Usage

```bash
pip install -r requirements.txt
# expects CelebA-HQ 256×256 images (.jpg) in data/celeba_hq_256/

python scripts/train_tokenizer.py   # 1. pre-train the wavelet tokenizer
python scripts/train_fm.py          # 2. train the flow (with periodic sampling)
python scripts/inference.py         # 3. sample by integrating the ODE in k
```

`scripts/train.py` is a minimal version of the flow training loop. Hyperparameters are set at the top of each script.

## Related

- Earlier approach (two-stage flow matching on LL / HF wavelet bands): [fm-wavegen](https://github.com/AtwMaxime/fm-wavegen)
- Du, W., Chang, S., Tang, J., Rong, Y., Wang, F., & Liu, S. (2024). *Flow Along the K-Amplitude for Generative Modeling*. [arXiv:2402.00914](https://arxiv.org/abs/2402.00914)

## License

[MIT](LICENSE)
