import os
import sys
import gc
import time
import numpy as np
import torch
import torch.nn as nn
import imageio
from PIL import Image

os.environ["HF_HOME"] = "/tmp/hf_cache"
os.environ["MUJOCO_GL"] = "egl"

sys.path.append("/kaggle/working/robot_brain")
from envs.tabletop_gym_env import HomeTabletopEnv
from models.pear_adapter import PEARAdapter
from models.neural_ode_moe import NeuralODEMoEPolicy
from train_qwen3_vl_distill import SpatioTemporalAligner

from transformers import AutoProcessor, AutoModelForImageTextToText, BitsAndBytesConfig
from peft import PeftModel


class Qwen3VLPolicyWrapper:
    """Inference wrapper for Qwen3-VL-8B + SpatioTemporalAligner + PEAR + Neural ODE/MoE."""
    def __init__(self, ckpt_path: str, device: str = "cuda:0"):
        self.device = torch.device(device)
        ckpt = torch.load(ckpt_path, map_location="cpu")

        student_id = ckpt.get("student_model_id", "Qwen/Qwen3-VL-8B-Instruct")
        lora_dir = ckpt["lora_adapter_dir"]
        proprio_dim = ckpt["proprio_dim"]
        action_dim = ckpt["action_dim"]
        chunk_size = ckpt["chunk_size"]
        sem_dim = ckpt.get("latent_dim", 512)

        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16,
        )
        self.processor = AutoProcessor.from_pretrained(student_id, trust_remote_code=True)
        self.processor.tokenizer.padding_side = "left"

        base_vlm = AutoModelForImageTextToText.from_pretrained(
            student_id,
            quantization_config=bnb_config,
            device_map={"": device},
            trust_remote_code=True,
        )
        self.vlm = PeftModel.from_pretrained(base_vlm, lora_dir).eval()

        hidden_size = getattr(getattr(self.vlm.config, "text_config", self.vlm.config), "hidden_size", 4096)
        aligner_sd = ckpt["token_aligner"]
        q_shape = aligner_sd["queries"].shape
        num_queries = q_shape.__getitem__(1)
        teacher_dim = q_shape.__getitem__(2)

        self.token_aligner = SpatioTemporalAligner(
            student_dim=hidden_size, teacher_dim=teacher_dim, num_queries=num_queries, num_heads=8
        ).to(self.device)
        self.token_aligner.load_state_dict(aligner_sd)
        self.token_aligner.eval()

        self.student_proj = nn.Sequential(
            nn.Linear(teacher_dim, 512),
            nn.LayerNorm(512),
            nn.GELU(),
            nn.Linear(512, sem_dim),
        ).to(self.device)
        self.student_proj.load_state_dict(ckpt["student_proj"])
        self.student_proj.eval()

        self.pear = PEARAdapter(sem_dim=sem_dim, proprio_dim=proprio_dim, latent_dim=256).to(self.device)
        self.pear.load_state_dict(ckpt["pear"])
        self.pear.eval()

        self.policy = NeuralODEMoEPolicy(
            latent_dim=256, action_dim=action_dim, horizon=chunk_size, num_experts=4, top_k=2
        ).to(self.device)
        self.policy.load_state_dict(ckpt["policy"])
        self.policy.eval()

    @torch.no_grad()
    def predict_chunk(self, rgb_img: np.ndarray, proprio: np.ndarray, instruction: str) -> np.ndarray:
        pil_img = Image.fromarray(rgb_img).convert("RGB")
        msg = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": f"Control robot to: {instruction}"}]}]
        text = self.processor.apply_chat_template(msg, tokenize=False, add_generation_prompt=True)

        inputs = self.processor(text=[text], images=[pil_img], padding=True, return_tensors="pt").to(self.device)
        vlm_out = self.vlm(**inputs, output_hidden_states=True)
        student_seq = vlm_out.hidden_states[-1].float()
        pad_mask = (inputs["attention_mask"] == 0) if "attention_mask" in inputs else None

        aligned = self.token_aligner(student_seq, key_padding_mask=pad_mask)
        z_sem = self.student_proj(aligned.mean(dim=1))

        prop_t = torch.from_numpy(proprio).float().unsqueeze(0).to(self.device)
        h0 = self.pear(z_sem, prop_t)
        pred_actions, _ = self.policy(h0)
        return pred_actions.squeeze(0).cpu().numpy()

    def close(self):
        del self.vlm, self.token_aligner, self.student_proj, self.pear, self.policy
        gc.collect()
        torch.cuda.empty_cache()


class LegacyBaselineWrapper:
    """Fallback loader for earlier baseline checkpoint (brain_distilled_best.pt)."""
    def __init__(self, ckpt_path: str, device: str = "cuda:0"):
        from models.vlm_backbone import VLMBackbone
        self.device = torch.device(device)
        ckpt = torch.load(ckpt_path, map_location="cpu")

        proprio_dim = ckpt.get("proprio_dim", 17)
        action_dim = ckpt.get("action_dim", 17)
        chunk_size = ckpt.get("chunk_size", 16)
        sem_dim = ckpt.get("latent_dim", 512)

        self.vlm = VLMBackbone(out_dim=sem_dim).to(self.device)
        if "vlm" in ckpt:
            self.vlm.load_state_dict(ckpt["vlm"], strict=False)
        self.vlm.eval()

        self.pear = PEARAdapter(sem_dim=sem_dim, proprio_dim=proprio_dim, latent_dim=256).to(self.device)
        self.pear.load_state_dict(ckpt["pear"])
        self.pear.eval()

        self.policy = NeuralODEMoEPolicy(
            latent_dim=256, action_dim=action_dim, horizon=chunk_size, num_experts=4, top_k=2
        ).to(self.device)
        self.policy.load_state_dict(ckpt["policy"])
        self.policy.eval()

    @torch.no_grad()
    def predict_chunk(self, rgb_img: np.ndarray, proprio: np.ndarray, instruction: str) -> np.ndarray:
        img_t = torch.from_numpy(rgb_img).permute(2, 0, 1).float().unsqueeze(0).to(self.device) / 255.0
        z_sem = self.vlm(img_t, [instruction])
        prop_t = torch.from_numpy(proprio).float().unsqueeze(0).to(self.device)
        h0 = self.pear(z_sem, prop_t)
        pred_actions, _ = self.policy(h0)
        return pred_actions.squeeze(0).cpu().numpy()

    def close(self):
        del self.vlm, self.pear, self.policy
        gc.collect()
        torch.cuda.empty_cache()


def load_policy_auto(ckpt_path: str, device: str = "cuda:0"):
    ckpt = torch.load(ckpt_path, map_location="cpu")
    if "lora_adapter_dir" in ckpt and "token_aligner" in ckpt:
        return Qwen3VLPolicyWrapper(ckpt_path, device=device)
    return LegacyBaselineWrapper(ckpt_path, device=device)


def evaluate_model(label: str, ckpt_path: str, num_episodes: int = 5, max_steps: int = 120, exec_horizon: int = 8, video_prefix: str = "eval"):
    print(f"\n==========================================", flush=True)
    print(f"Evaluating: {label} ({ckpt_path})", flush=True)
    print(f"==========================================", flush=True)

    agent = load_policy_auto(ckpt_path, device="cuda:0")
    env = HomeTabletopEnv()

    successes = 0
    max_lifts = []
    latencies_ms = []
    jerks = []

    for ep in range(num_episodes):
        np.random.seed(100 + ep)
        obs = env.reset()
        instruction = obs.get("instruction", "Pick up the red water cup from the table")
        init_obj_z = float(env.data.xpos[env.cup_id][2])
        peak_z = init_obj_z

        frames = []
        executed_actions = []
        step = 0
        info = {}

        while step < max_steps:
            rgb = obs["rgb"]
            proprio = obs["proprio"]

            t0 = time.perf_counter()
            action_chunk = agent.predict_chunk(rgb, proprio, instruction)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            latencies_ms.append(dt_ms)

            for k in range(min(exec_horizon, len(action_chunk))):
                act = action_chunk[k]
                obs = env.step(act)
                done, info = False, {}
                executed_actions.append(act)
                if ep == 0:
                    frames.append(obs["rgb"])
                peak_z = max(peak_z, float(env.data.xpos[env.cup_id][2]))
                step += 1
                if done or step >= max_steps:
                    break

        lift_cm = max(0.0, (peak_z - init_obj_z) * 100.0)
        is_success = lift_cm >= 4.0 or bool(info.get("success", False))
        successes += int(is_success)
        max_lifts.append(lift_cm)

        acts_arr = np.asarray(executed_actions)
        if len(acts_arr) >= 3:
            accel = acts_arr[2:] - 2 * acts_arr[1:-1] + acts_arr[:-2]
            jerks.append(float(np.mean(np.abs(accel))))

        if ep == 0 and len(frames) > 0:
            os.makedirs("/kaggle/working/videos", exist_ok=True)
            vid_path = f"/kaggle/working/videos/{video_prefix}_ep0.mp4"
            imageio.mimsave(vid_path, frames, fps=15)
            print(f"  [Video Saved] {vid_path}", flush=True)

        print(f"  Episode {ep+1}/{num_episodes}: Lift = {lift_cm:.2f} cm | Success = {is_success}", flush=True)

    if hasattr(env, "renderer"):
        env.renderer.close()
    del env
    agent.close()

    return {
        "model": label,
        "success_rate": (successes / num_episodes) * 100.0,
        "mean_lift_cm": float(np.mean(max_lifts)),
        "mean_jerk": float(np.mean(jerks)) if jerks else 0.0,
        "latency_ms": float(np.mean(latencies_ms)),
    }


if __name__ == "__main__":
    # ckpt_old = "/kaggle/working/robot_brain/checkpoints/brain_distilled_best.pt"
    ckpt_new = "/kaggle/working/robot_brain/checkpoints/brain_praxis_qwen3vl_best.pt"

    results = []
    # if os.path.exists(ckpt_old):
    #     results.append(evaluate_model("Baseline (brain_distilled_best)", ckpt_old, num_episodes=5, video_prefix="eval_baseline"))
    if os.path.exists(ckpt_new):
        results.append(evaluate_model("Praxis-1-YAM + Qwen3-VL-8B", ckpt_new, num_episodes=5, video_prefix="eval_praxis_qwen3vl"))

    print("\n================ SIDE-BY-SIDE BENCHMARK ================", flush=True)
    print(f"{'Model':<32} | {'Success':<8} | {'Lift(cm)':<9} | {'Jerk':<8} | {'Latency(ms)':<11}")
    print("-" * 78)
    for r in results:
        print(f"{r['model']:<32} | {r['success_rate']:>6.1f}% | {r['mean_lift_cm']:>8.2f} | {r['mean_jerk']:>8.4f} | {r['latency_ms']:>10.1f}")
