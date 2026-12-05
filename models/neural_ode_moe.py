import torch
import torch.nn as nn
import torch.nn.functional as F


class SparseMoEVectorField(nn.Module):
    def __init__(self, latent_dim: int = 256, num_experts: int = 4, top_k: int = 2):
        super().__init__()
        self.num_experts = num_experts
        self.top_k = top_k
        in_dim = latent_dim + 1
        self.router = nn.Linear(in_dim, num_experts)
        self.experts = nn.ModuleList([
            nn.Sequential(
                nn.Linear(in_dim, latent_dim * 2),
                nn.SiLU(),
                nn.Linear(latent_dim * 2, latent_dim),
            )
            for _ in range(num_experts)
        ])

    def forward(self, t: torch.Tensor, h: torch.Tensor):
        t_vec = t.expand(h.shape[0], 1)
        inp = torch.cat([h, t_vec], dim=-1)
        logits = self.router(inp)
        probs = F.softmax(logits, dim=-1)

        topk_vals, topk_idx = torch.topk(probs, self.top_k, dim=-1)
        topk_vals = topk_vals / (topk_vals.sum(dim=-1, keepdim=True) + 1e-6)

        dh = torch.zeros_like(h)
        for k in range(self.top_k):
            idx = topk_idx[:, k]
            weight = topk_vals[:, k].unsqueeze(-1)
            for e_id in range(self.num_experts):
                mask = (idx == e_id)
                if mask.any():
                    dh[mask] += weight[mask] * self.experts[e_id](inp[mask])

        importance = probs.mean(dim=0)
        aux_loss = self.num_experts * torch.sum(importance * importance)
        return dh, aux_loss


class NeuralODEMoEPolicy(nn.Module):
    def __init__(self, latent_dim: int = 256, action_dim: int = 17, horizon: int = 16, num_experts: int = 4, top_k: int = 2):
        super().__init__()
        self.horizon = horizon
        self.action_dim = action_dim
        self.vector_field = SparseMoEVectorField(latent_dim=latent_dim, num_experts=num_experts, top_k=top_k)
        self.action_head = nn.Sequential(
            nn.LayerNorm(latent_dim),
            nn.Linear(latent_dim, latent_dim),
            nn.GELU(),
            nn.Linear(latent_dim, action_dim),
        )

    def _rk4_step(self, h: torch.Tensor, t: torch.Tensor, dt: float):
        k1, l1 = self.vector_field(t, h)
        k2, l2 = self.vector_field(t + 0.5 * dt, h + 0.5 * dt * k1)
        k3, l3 = self.vector_field(t + 0.5 * dt, h + 0.5 * dt * k2)
        k4, l4 = self.vector_field(t + dt, h + dt * k3)
        h_next = h + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
        aux_loss = 0.25 * (l1 + l2 + l3 + l4)
        return h_next, aux_loss

    def forward(self, h0: torch.Tensor):
        dt = 1.0 / self.horizon
        h = h0
        traj_actions = []
        total_aux = 0.0
        for step in range(self.horizon):
            t = torch.tensor(step * dt, device=h0.device, dtype=h0.dtype)
            h, aux = self._rk4_step(h, t, dt)
            total_aux = total_aux + aux
            traj_actions.append(self.action_head(h))
        actions = torch.stack(traj_actions, dim=1)
        return actions, total_aux / self.horizon
