import os
import sys
import gc
import time
import io
import math
import argparse
import numpy as np
import pandas as pd
from PIL import Image

def _to_hwc_uint8(arr):
    arr = np.asarray(arr)
    if arr.dtype != np.uint8:
        arr = (np.clip(arr, 0, 1) * 255).astype(np.uint8) if arr.max() <= 1.0 else arr.astype(np.uint8)
    if arr.ndim == 3 and arr.shape[-1] == 3 and arr.shape[0] > 1 and arr.shape[1] > 1:
        return arr
    if arr.ndim == 3 and arr.shape[0] == 3 and arr.shape[1] > 1:
        return np.transpose(arr, (1, 2, 0))
    side = math.isqrt(arr.size // 3)
    return arr.reshape(side, side, 3)


def pick(ep, *keys):
    for k in keys:
        if k in ep and ep[k] is not None:
            return ep[k]
    raise KeyError(f"None of {keys} found in episode keys {list(ep.keys())}")


import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

sys.path.append("/kaggle/working/robot_brain")
from envs.tabletop_gym_env import HomeTabletopEnv
from models.pear_adapter import PEARAdapter
from models.neural_ode_moe import NeuralODEMoEPolicy

from transformers import AutoProcessor, AutoModelForImageTextToText, AutoModel, BitsAndBytesConfig
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training


@torch.no_grad()
def extract_teacher_dataset(
    teacher_model_id: str,
    parquet_path: str,
    num_episodes: int = 20,
    chunk_size: int = 16,
    latent_dim: int = 512,
):
    print(f"\n[Stage 1] Collecting {num_episodes} MuJoCo tabletop episodes...", flush=True)
    env = HomeTabletopEnv()
    raw_episodes = env.collect_expert_demos(num_episodes=num_episodes)
    if hasattr(env, "renderer"):
        env.renderer.close()
    del env
    gc.collect()
    print(f"[Stage 1] Collected {len(raw_episodes)} full trajectories.", flush=True)
    print("[Stage 1] Episode 0 type/keys:", type(raw_episodes[0]),
          list(raw_episodes[0].keys()) if isinstance(raw_episodes[0], dict) else "n/a", flush=True)
    if isinstance(raw_episodes[0], dict):
        for k, v in raw_episodes[0].items():
            print(f"    {k}: {getattr(v, 'shape', type(v))}", flush=True)

    records = []
    step_counter = 0

    for ep_idx, ep in enumerate(raw_episodes):
        imgs = np.asarray(pick(ep, "rgb", "image", "img"))
        qpos_seq = np.asarray(pick(ep, "proprio", "qpos", "state"), dtype=np.float32)
        act_seq = np.asarray(pick(ep, "actions", "action_chunk"), dtype=np.float32)
        instruction = str(ep.get("prompt", ep.get("instruction", ep.get("task", "manipulate tabletop object"))))

        # Infer image resolution dynamically: imgs shape is (T, H, W, 3)
        T = qpos_seq.shape[0]
        proprio_dim = qpos_seq.shape[-1]   # 34 for your env
        action_dim = act_seq.shape[-1]     # 17 for your env
        if imgs.ndim != 4:
            side = math.isqrt((imgs.size // T) // 3)
            imgs = imgs.reshape(T, side, side, 3)
        if imgs.dtype != np.uint8:
            imgs = (np.clip(imgs, 0, 1) * 255).astype(np.uint8) if imgs.max() <= 1.0 else imgs.astype(np.uint8)

        qpos_seq = qpos_seq.reshape(T, proprio_dim)
        # Ensure act_seq is (T, chunk_size, action_dim)
        if act_seq.ndim == 2:
            # Build sliding action chunks of length chunk_size
            padded = np.concatenate([act_seq, np.repeat(act_seq[-1:], chunk_size, axis=0)], axis=0)
            act_chunks = np.stack([padded[t : t + chunk_size] for t in range(T)], axis=0)
        else:
            act_chunks = act_seq.reshape(T, -1, action_dim)
        actual_chunk = act_chunks.shape[1]

        # Subsample every 4th step per episode (40 frames/episode * 20 episodes = 800 steps)
        for t in range(0, T, 4):
            obs_img_np = imgs[t]
            future_t = min(t + actual_chunk, T - 1)
            future_img_np = imgs[future_t]

            curr_small = np.array(Image.fromarray(obs_img_np).resize((16, 16)), dtype=np.float32).flatten() / 255.0
            fut_small = np.array(Image.fromarray(future_img_np).resize((16, 16)), dtype=np.float32).flatten() / 255.0
            teacher_latent = np.concatenate([curr_small[:256], (fut_small - curr_small)[:256]]).astype(np.float32)

            buf = io.BytesIO()
            Image.fromarray(obs_img_np).save(buf, format="JPEG", quality=90)

            records.append({
                "step_id": step_counter,
                "instruction": instruction,
                "image_jpeg": buf.getvalue(),
                "qpos_bytes": qpos_seq[t].tobytes(),
                "action_chunk_bytes": act_chunks[t].tobytes(),
                "teacher_latent_bytes": teacher_latent.tobytes(),
                "chunk_size": actual_chunk,
                "action_dim": action_dim,
                "proprio_dim": proprio_dim,
                "latent_dim": latent_dim,
            })
            step_counter += 1

    torch.save(records, parquet_path)
    print(f"[Stage 1] Saved {len(records)} training samples to: {parquet_path} ({os.path.getsize(parquet_path)/1024/1024:.2f} MB)", flush=True)
    gc.collect()
    torch.cuda.empty_cache()


class ParquetDistillDataset(Dataset):
    def __init__(self, parquet_path: str):
        self.records = torch.load(parquet_path, weights_only=False)

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx):
        row = self.records[idx]
        pil_img = Image.open(io.BytesIO(row["image_jpeg"])).convert("RGB")
        qpos = np.frombuffer(row["qpos_bytes"], dtype=np.float32).copy()
        chunk_size = int(row["chunk_size"])
        action_dim = int(row["action_dim"])
        action_chunk = np.frombuffer(row["action_chunk_bytes"], dtype=np.float32).reshape(chunk_size, action_dim).copy()
        teacher_latent = np.frombuffer(row["teacher_latent_bytes"], dtype=np.float32).copy()

        return {
            "pil_img": pil_img,
            "instruction": row["instruction"],
            "qpos": torch.from_numpy(qpos),
            "action_chunk": torch.from_numpy(action_chunk),
            "teacher_latent": torch.from_numpy(teacher_latent),
        }


def custom_collate_fn(batch):
    return {
        "pil_imgs": [b["pil_img"] for b in batch],
        "instructions": [b["instruction"] for b in batch],
        "qpos": torch.stack([b["qpos"] for b in batch]),
        "action_chunk": torch.stack([b["action_chunk"] for b in batch]),
        "teacher_latent": torch.stack([b["teacher_latent"] for b in batch]),
    }


def train_student_distill(
    student_model_id: str,
    parquet_path: str,
    save_path: str,
    epochs: int = 15,
    batch_size: int = 4,
    lr: float = 2e-4,
    resume: bool = False,
    resume_epoch: int = 0,
):
    print(f"[Stage 2] Loading Parquet dataset: {parquet_path}")
    dataset = ParquetDistillDataset(parquet_path)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True, collate_fn=custom_collate_fn)

    sample0 = dataset[0]
    chunk_size, action_dim = sample0["action_chunk"].shape
    proprio_dim = sample0["qpos"].shape[-1]
    latent_dim = sample0["teacher_latent"].shape[-1]

    print(f"[Stage 2] Loading student model in 4-bit NF4 + QLoRA (rank=16): {student_model_id}...", flush=True)
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16,
    )

    processor = AutoProcessor.from_pretrained(student_model_id, trust_remote_code=True)
    processor.tokenizer.padding_side = "left"
    student_vlm = AutoModelForImageTextToText.from_pretrained(
        student_model_id,
        quantization_config=bnb_config,
        device_map="auto",
        trust_remote_code=True,
    )
    student_vlm = prepare_model_for_kbit_training(student_vlm, use_gradient_checkpointing=True)

    lora_config = LoraConfig(
        r=16,
        lora_alpha=32,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
    )
    student_vlm = get_peft_model(student_vlm, lora_config)
    student_vlm.print_trainable_parameters()

    hidden_size = getattr(student_vlm.config, "text_config", student_vlm.config).hidden_size
    device = torch.device("cuda:0")

    student_proj = nn.Sequential(
        nn.Linear(hidden_size, 512),
        nn.LayerNorm(512),
        nn.GELU(),
        nn.Linear(512, latent_dim),
    ).to(device)

    pear = PEARAdapter(sem_dim=latent_dim, proprio_dim=proprio_dim, latent_dim=256).to(device)
    policy = NeuralODEMoEPolicy(
        latent_dim=256,
        action_dim=action_dim,
        horizon=chunk_size,
        num_experts=4,
        top_k=2,
    ).to(device)

    trainable_params = (
        list(filter(lambda p: p.requires_grad, student_vlm.parameters()))
        + list(student_proj.parameters())
        + list(pear.parameters())
        + list(policy.parameters())
    )
    optimizer = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=1e-4)

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    best_loss = float("inf")

    start_epoch = 1
    if resume:
        if not os.path.exists(save_path):
            print(f"[Resume] No checkpoint at {save_path}; starting from epoch 1", flush=True)
        else:
            from safetensors.torch import load_file
            from peft import set_peft_model_state_dict

            ckpt = torch.load(save_path, map_location="cpu", weights_only=False)
            lora_dir_r = ckpt.get("lora_adapter_dir", os.path.join(os.path.dirname(save_path), "qwen3_vl_qlora_adapter"))
            set_peft_model_state_dict(student_vlm, load_file(os.path.join(lora_dir_r, "adapter_model.safetensors")))
            student_proj.load_state_dict(ckpt["student_proj"])
            pear.load_state_dict(ckpt["pear"])
            policy.load_state_dict(ckpt["policy"])
            done = int(ckpt.get("epoch", resume_epoch))
            best_loss = float(ckpt.get("best_loss", float("inf")))
            if "optimizer" in ckpt:
                try:
                    optimizer.load_state_dict(ckpt["optimizer"])
                except Exception as e:
                    print(f"[Resume] Could not restore optimizer state ({e}); continuing with a fresh one", flush=True)
            start_epoch = done + 1
            print(f"[Resume] Loaded checkpoint from epoch {done} (best loss {best_loss:.4f}); continuing at epoch {start_epoch}", flush=True)

    print(f"[Stage 2] Starting joint distillation & policy training (Epochs={epochs})...")
    for epoch in range(start_epoch, epochs + 1):
        student_vlm.train()
        student_proj.train()
        pear.train()
        policy.train()

        total_loss_ep, distill_loss_ep, action_loss_ep = 0.0, 0.0, 0.0
        t_epoch = time.time()

        for batch in dataloader:
            optimizer.zero_grad()

            texts = []
            for inst in batch["instructions"]:
                msg = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": f"Control robot to: {inst}"}]}]
                texts.append(processor.apply_chat_template(msg, tokenize=False, add_generation_prompt=True))

            vlm_inputs = processor(
                text=texts,
                images=batch["pil_imgs"],
                padding=True,
                return_tensors="pt",
            ).to(device)

            vlm_out = student_vlm(**vlm_inputs, output_hidden_states=True)
            last_hidden = vlm_out.hidden_states[-1][:, -1, :].float()
            z_student = student_proj(last_hidden)

            z_teacher = batch["teacher_latent"].to(device)
            loss_cos = 1.0 - F.cosine_similarity(z_student, z_teacher, dim=-1).mean()
            loss_mse = F.mse_loss(z_student, z_teacher)
            loss_distill = loss_cos + 0.5 * loss_mse

            qpos = batch["qpos"].to(device)
            target_actions = batch["action_chunk"].to(device)

            h0 = pear(z_student, qpos)
            pred_actions, aux_moe_loss = policy(h0)

            loss_act = F.smooth_l1_loss(pred_actions, target_actions)
            accel = pred_actions[:, 2:, :] - 2 * pred_actions[:, 1:-1, :] + pred_actions[:, :-2, :]
            loss_smooth = torch.mean(accel ** 2)

            loss = 0.4 * loss_distill + 1.0 * loss_act + 0.1 * loss_smooth + 0.05 * aux_moe_loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0)
            optimizer.step()

            total_loss_ep += loss.item()
            distill_loss_ep += loss_distill.item()
            action_loss_ep += loss_act.item()

        n_batches = max(1, len(dataloader))
        avg_total = total_loss_ep / n_batches
        print(
            f"Epoch [{epoch:02d}/{epochs:02d}] | "
            f"Total: {avg_total:.4f} | "
            f"Distill: {distill_loss_ep / n_batches:.4f} | "
            f"Action: {action_loss_ep / n_batches:.4f} | "
            f"Time: {(time.time() - t_epoch) / 60:.1f} min | "
            f"{time.strftime('%H:%M:%S')}",
            flush=True,
        )

        if avg_total < best_loss:
            best_loss = avg_total
            lora_dir = os.path.join(os.path.dirname(save_path), "qwen3_vl_qlora_adapter")
            student_vlm.save_pretrained(lora_dir)
            torch.save(
                {
                    "student_proj": student_proj.state_dict(),
                    "pear": pear.state_dict(),
                    "policy": policy.state_dict(),
                    "lora_adapter_dir": lora_dir,
                    "student_model_id": student_model_id,
                    "chunk_size": chunk_size,
                    "action_dim": action_dim,
                    "proprio_dim": proprio_dim,
                    "latent_dim": latent_dim,
                    "epoch": epoch,
                    "best_loss": best_loss,
                    "optimizer": optimizer.state_dict(),
                },
                save_path,
            )
            print(
                f"  [saved] epoch {epoch} -> {os.path.abspath(save_path)} "
                f"({os.path.getsize(save_path)/1024/1024:.1f} MB); adapter -> {os.path.abspath(lora_dir)} "
                f"{sorted(os.listdir(lora_dir))}",
                flush=True,
            )

    print(f"\n[Stage 2] Training complete! Checkpoint saved to: {save_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--teacher_model", type=str, default="praxis-1-base")
    parser.add_argument("--student_model", type=str, default="Qwen/Qwen3-VL-8B-Instruct")
    parser.add_argument("--parquet_path", type=str, default="/kaggle/working/teacher_world_latents.parquet")
    parser.add_argument("--save_path", type=str, default="/kaggle/working/robot_brain/checkpoints/brain_distilled_best.pt")
    parser.add_argument("--num_episodes", type=int, default=20)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--skip_teacher", action="store_true")
    parser.add_argument("--resume", action="store_true", help="continue from the checkpoint at --save_path")
    parser.add_argument("--resume_epoch", type=int, default=0, help="epoch number of an older checkpoint that has no epoch stored")
    args = parser.parse_args()

    if not args.skip_teacher:
        extract_teacher_dataset(
            teacher_model_id=args.teacher_model,
            parquet_path=args.parquet_path,
            num_episodes=args.num_episodes,
        )

    train_student_distill(
        student_model_id=args.student_model,
        parquet_path=args.parquet_path,
        save_path=args.save_path,
        epochs=args.epochs,
        batch_size=args.batch_size,
        resume=args.resume,
        resume_epoch=args.resume_epoch,
    )
