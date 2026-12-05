import os
os.environ.setdefault("MUJOCO_GL", "egl")

import yaml
import torch
import numpy as np
import mujoco
import mediapy as media

from envs.tabletop_gym_env import HomeTabletopEnv
from models.pear_adapter import PEARAdapter
from models.neural_ode_moe import NeuralODEMoEPolicy
from models.student_qwen3_vl import LightweightVisionBackbone


def main():
    with open("configs/brain_config.yaml", "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load("checkpoints/brain_policy.pt", map_location=device)

    backbone = LightweightVisionBackbone(out_dim=512).to(device)
    pear = PEARAdapter(sem_dim=512, proprio_dim=cfg["robot"]["proprio_dim"], latent_dim=cfg["pear"]["latent_dim"]).to(device)
    policy = NeuralODEMoEPolicy(
        latent_dim=cfg["pear"]["latent_dim"],
        action_dim=cfg["robot"]["action_dim"],
        horizon=cfg["robot"]["action_horizon"],
        num_experts=cfg["neural_ode_moe"]["num_experts"],
        top_k=cfg["neural_ode_moe"]["top_k"],
    ).to(device)

    backbone.load_state_dict(ckpt["backbone"])
    pear.load_state_dict(ckpt["pear"])
    policy.load_state_dict(ckpt["policy"])
    backbone.eval(); pear.eval(); policy.eval()

    env = HomeTabletopEnv()
    obs_renderer = mujoco.Renderer(env.model, height=480, width=640)
    frames = []

    for task_id, task_name in [(0, "Pick Water Cup"), (1, "Wipe Table Cloth")]:
        print(f"Evaluating closed-loop policy on task: {task_name}")
        obs = env.reset(randomize=True)
        for step in range(140):
            if step % 4 == 0:
                rgb_t = torch.from_numpy(obs["rgb"]).permute(2, 0, 1).float().unsqueeze(0).to(device) / 255.0
                prop_t = torch.from_numpy(obs["proprio"]).float().unsqueeze(0).to(device)
                tid_t = torch.tensor([task_id], device=device)
                with torch.no_grad():
                    sem = backbone(rgb_t, tid_t)
                    h0 = pear(sem, prop_t)
                    chunk, _ = policy(h0)
                action_queue = chunk[0].cpu().numpy()

            act = action_queue[step % 4]
            obs = env.step(act)

            obs_renderer.update_scene(env.data, camera="observer_cam")
            frames.append(obs_renderer.render().copy())

    obs_renderer.close()
    out_video = "eval_brain_closed_loop.mp4"
    media.write_video(out_video, frames, fps=30)
    print(f"Saved closed-loop evaluation video to {out_video}")


if __name__ == "__main__":
    main()
