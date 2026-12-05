import torch
import torch.nn as nn


class PEARAdapter(nn.Module):
    def __init__(self, sem_dim: int, proprio_dim: int = 34, latent_dim: int = 256, num_heads: int = 4, dropout: float = 0.1):
        super().__init__()
        self.sem_proj = nn.Sequential(
            nn.Linear(sem_dim, latent_dim),
            nn.LayerNorm(latent_dim),
            nn.GELU(),
        )
        self.proprio_proj = nn.Sequential(
            nn.Linear(proprio_dim, latent_dim),
            nn.LayerNorm(latent_dim),
            nn.GELU(),
            nn.Linear(latent_dim, latent_dim),
            nn.LayerNorm(latent_dim),
        )
        self.cross_attn = nn.MultiheadAttention(embed_dim=latent_dim, num_heads=num_heads, dropout=dropout, batch_first=True)
        self.fusion_norm = nn.LayerNorm(latent_dim)
        self.ffn = nn.Sequential(
            nn.Linear(latent_dim, latent_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(latent_dim * 2, latent_dim),
            nn.LayerNorm(latent_dim),
        )

    def forward(self, sem_feat: torch.Tensor, proprio: torch.Tensor) -> torch.Tensor:
        z_s = self.sem_proj(sem_feat).unsqueeze(1)
        z_p = self.proprio_proj(proprio).unsqueeze(1)
        attn_out, _ = self.cross_attn(query=z_p, key=z_s, value=z_s)
        h = self.fusion_norm(z_p + attn_out)
        h = self.ffn(h) + h
        return h.squeeze(1)
