import torch
import torch.nn as nn
import math
import sys
sys.path.append(".")

class TransformerBlock(nn.Module):
    def __init__(self, dim, num_heads, mlp_ratio=4.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn1 = nn.MultiheadAttention(embed_dim=dim, num_heads=num_heads, batch_first=True)
        self.norm2 = nn.LayerNorm(dim)
        self.attn2 = nn.MultiheadAttention(embed_dim=dim, num_heads=num_heads, batch_first=True)
        self.norm3 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, int(dim * mlp_ratio)),
            nn.GELU(),
            nn.Linear(int(dim * mlp_ratio), dim),
        )

    def forward(self, x):
        x = x + self.attn1(self.norm1(x), self.norm1(x), self.norm1(x))[0]
        x = x + self.attn2(self.norm2(x), self.norm2(x), self.norm2(x))[0]
        x = x + self.mlp(self.norm3(x))
        return x

class DiTForKFlow(nn.Module):
    def __init__(self, tokenizer, token_dim=512, depth=12, num_heads=8):
        super().__init__()
        self.tokenizer = tokenizer
        self.token_dim = token_dim

        # Embedding for the scale parameter k
        self.k_embed = nn.Linear(1, token_dim)

        # Learned positional embedding from scalar index [0, N) → token_dim
        self.pos_embed_layer = nn.Linear(1, token_dim)

        self.transformer = nn.Sequential(
            *[TransformerBlock(token_dim, num_heads) for _ in range(depth)]
        )
        self.norm = nn.LayerNorm(token_dim)
        self.output_proj = nn.Linear(token_dim, token_dim)

    def forward(self, coeffs: dict, k: float, tokenize:bool) -> torch.Tensor:
        if tokenize: 
            tokens = coeffs
        else: 
            # Tokenize wavelet coefficients internally
            tokens = self.tokenizer(coeffs)  # shape (S*k^2, token_dim)



        # Keep only useful levels: real + interpolated
        num_tokens_per_level = self.tokenizer.k ** 2
        max_level = math.floor(k) + 1
        tokens = tokens[: , :max_level * num_tokens_per_level, :]  # (N_tokens, token_dim)
        B, T, D = tokens.shape
        T_used = tokens.shape[1]

        # k embedding (same for all tokens)
        k_tensor = torch.tensor([k], dtype=torch.float32, device=tokens.device).view(1, 1)  # (1,1)
        k_emb = self.k_embed(k_tensor).view(1, 1, -1)  # (1,1,D)
        k_emb = k_emb.expand(B, T, D)

        # Positional encoding: learned embedding from token index
        pos_ids = torch.arange(T, device=tokens.device).float().view(1, T_used, 1)  # (1,T,1)
        pos_emb = self.pos_embed_layer(pos_ids).expand(B, T, D)  # ✅ Match (B,T,D)
        

        # Combine all embeddings
        x = tokens + k_emb + pos_emb

        # Transformer
        x = self.transformer(x)
        x = self.norm(x)
        return self.output_proj(x)  # (N_tokens, token_dim)