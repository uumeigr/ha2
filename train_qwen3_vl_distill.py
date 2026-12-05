import os
import sys
import json
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from safetensors.torch import load_file
from torch.utils.data import Dataset, DataLoader

os.environ["HF_HOME"] = "/tmp/hf_cache"
os.environ["HF_XET_HIGH_PERFORMANCE"] = "1"

sys.path.append("/kaggle/working/robot_brain")
from models.pear_adapter import PEARAdapter
from models.neural_ode_moe import NeuralODEMoEPolicy

from transformers import AutoProcessor, AutoModelForImageTextToText, BitsAndBytesConfig
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training


class SpatioTemporalAligner(nn.Module):
    """Cross-Attention / Q-Former projector aligning student VLM sequence tokens to teacher [B, 16, 3072]."""
    def __init__(self, student_dim: int = 4096, teacher_dim: int = 3072, num_queries: int = 16, num_heads: int = 8):
        super().__init__()
        self.queries = nn.Parameter(torch.randn(1, num_queries, teacher_dim) * 0.02)
        self.kv_proj = nn.Linear(student_dim, teacher_dim)
        self.cross_attn = nn.MultiheadAttention(embed_dim=teacher_dim, num_heads=num_heads, batch_first=True)
        self.norm1 = nn.LayerNorm(teacher_dim)
        self.ffn = nn.Sequential(
            nn.Linear(teacher_dim, teacher_dim),
            nn.GELU(),
            nn.Linear(teacher_dim, teacher_dim),
        )
        self.norm2 = nn.LayerNorm(teacher_dim)

    def forward(self, student_seq: torch.Tensor, key_padding_mask: torch.Tensor = None) -> torch.Tensor:
        B = student_seq.shape[0]
        q = self.queries.expand(B, -1, -1)
        kv = self.kv_proj(student_seq)
        attn_out, _ = self.cross_attn(query=q, key=kv, value=kv, key_padding_mask=key_padding_mask)
        x = self.norm1(q + attn_out)
        x = self.norm2(x + self.ffn(x))
        return x


class SafetensorsDistillDataset(Dataset):
    def __init__(
        self,
        data_dir: str = "/kaggle/working/robot_dataset",
        teacher_latent_file: str = "/kaggle/working/teacher_latents.safetensors",
    ):
        self.data_dir = data_dir
        self.proprio = load_file(os.path.join(data_dir, "proprio.safetensors"))["proprio"]
        self.actions = load_file(os.path.join(data_dir, "actions.safetensors"))["action_chunk"]
        self.teacher_tokens = load_file(teacher_latent_file)["teacher_tokens"]
        with open(os.path.join(data_dir, "metadata.json"), "r") as f:
            self.meta = json.load(f)

    def __len__(self):
        return len(self.meta)

    def __getitem__(self, idx):
        info = self.meta[idx]
        pil_img = Image.open(os.path.join(self.data_dir, info["image_file"])).convert("RGB")
        return {
            "pil_img": pil_img,
            "instruction": info["instruction"],
            "proprio": self.proprio[idx],
            "action_chunk": self.actions[idx],
            "teacher_tokens": self.teacher_tokens[idx],
        }


def collate_fn(batch):
    return {
        "pil_imgs": [b["pil_img"] for b in batch],
        "instructions": [b["instruction"] for b in batch],
        "proprio": torch.stack([b["proprio"] for b in batch]),
        "action_chunk": torch.stack([b["action_chunk"] for b in batch]),
        "teacher_tokens": torch.stack([b["teacher_tokens"] for b in batch]),
    }


def train_distilled_brain(
    student_model_id: str = "Qwen/Qwen3-VL-8B-Instruct",
    data_dir: str = "/kaggle/working/robot_dataset",
    teacher_latent_file: str = "/kaggle/working/teacher_latents.safetensors",
    save_path: str = "/kaggle/working/robot_brain/checkpoints/brain_praxis_qwen3vl_best.pt",
    epochs: int = 8,
    batch_size: int = 4,
    lr: float = 2e-4,
    resume: bool = False,
):
    dataset = SafetensorsDistillDataset(data_dir=data_dir, teacher_latent_file=teacher_latent_file)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, collate_fn=collate_fn)

    s0 = dataset[0]
    proprio_dim = s0["proprio"].shape[-1]
    chunk_size, action_dim = s0["action_chunk"].shape
    num_t_tokens, teacher_dim = s0["teacher_tokens"].shape

    print(f"[Stage 2] Loading {student_model_id} in 4-bit NF4 + QLoRA (rank=16)...", flush=True)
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

    lora_cfg = LoraConfig(
        r=16,
        lora_alpha=32,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
    )
    student_vlm = get_peft_model(student_vlm, lora_cfg)
    student_vlm.print_trainable_parameters()

    hidden_size = getattr(getattr(student_vlm.config, "text_config", student_vlm.config), "hidden_size", 4096)
    device = torch.device("cuda:0")

    token_aligner = SpatioTemporalAligner(
        student_dim=hidden_size,
        teacher_dim=teacher_dim,
        num_queries=num_t_tokens,
        num_heads=8,
    ).to(device)

    sem_dim = 512
    student_proj = nn.Sequential(
        nn.Linear(teacher_dim, 512),
        nn.LayerNorm(512),
        nn.GELU(),
        nn.Linear(512, sem_dim),
    ).to(device)

    pear = PEARAdapter(sem_dim=sem_dim, proprio_dim=proprio_dim, latent_dim=256).to(device)
    policy = NeuralODEMoEPolicy(
        latent_dim=256,
        action_dim=action_dim,
        horizon=chunk_size,
        num_experts=4,
        top_k=2,
    ).to(device)

    trainable_params = (
        list(filter(lambda p: p.requires_grad, student_vlm.parameters()))
        + list(token_aligner.parameters())
        + list(student_proj.parameters())
        + list(pear.parameters())
        + list(policy.parameters())
    )
    optimizer = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=1e-4)

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    best_loss = float("inf")
    last_path = save_path.replace("_best.pt", "_last.pt") if save_path.endswith("_best.pt") else save_path + ".last"

    start_epoch = 1
    if resume:
        src = last_path if os.path.exists(last_path) else save_path
        if not os.path.exists(src):
            print(f"[Resume] No checkpoint at {last_path} or {save_path}; starting from epoch 1", flush=True)
        else:
            from safetensors.torch import load_file as _load_st
            from peft import set_peft_model_state_dict
            ck = torch.load(src, map_location="cpu", weights_only=False)
            set_peft_model_state_dict(student_vlm, _load_st(os.path.join(ck["lora_adapter_dir"], "adapter_model.safetensors")))
            token_aligner.load_state_dict(ck["token_aligner"])
            student_proj.load_state_dict(ck["student_proj"])
            pear.load_state_dict(ck["pear"])
            policy.load_state_dict(ck["policy"])
            best_loss = float(ck.get("best_loss", float("inf")))
            if "optimizer" in ck:
                try:
                    optimizer.load_state_dict(ck["optimizer"])
                except Exception as e:
                    print(f"[Resume] Could not restore optimizer state ({e}); continuing with a fresh one", flush=True)
            start_epoch = int(ck.get("epoch", 0)) + 1
            print(f"[Resume] Loaded {src} (epoch {start_epoch - 1}, best loss {best_loss:.4f}); continuing at epoch {start_epoch}", flush=True)
    if start_epoch > epochs:
        print(f"[Resume] Already trained {start_epoch - 1} epochs (>= {epochs}); nothing to do", flush=True)

    for epoch in range(start_epoch, epochs + 1):
        student_vlm.train()
        token_aligner.train()
        student_proj.train()
        pear.train()
        policy.train()

        ep_total, ep_distill, ep_act = 0.0, 0.0, 0.0
        n_skipped = 0

        for batch in loader:
            optimizer.zero_grad()

            texts = []
            for inst in batch["instructions"]:
                msg = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": f"Control robot to: {inst}"}]}]
                texts.append(processor.apply_chat_template(msg, tokenize=False, add_generation_prompt=True))

            vlm_inputs = processor(text=texts, images=batch["pil_imgs"], padding=True, return_tensors="pt").to(device)
            vlm_out = student_vlm(**vlm_inputs, output_hidden_states=True)
            student_seq = vlm_out.hidden_states[-1].float()
            pad_mask = (vlm_inputs["attention_mask"] == 0) if "attention_mask" in vlm_inputs else None

            aligned_student_tokens = token_aligner(student_seq, key_padding_mask=pad_mask)
            teacher_tokens = batch["teacher_tokens"].to(device)

            loss_cos = 1.0 - F.cosine_similarity(aligned_student_tokens, teacher_tokens, dim=-1).mean()
            loss_sl1 = F.smooth_l1_loss(aligned_student_tokens, teacher_tokens)
            loss_distill = loss_cos + loss_sl1

            z_sem = student_proj(aligned_student_tokens.mean(dim=1))
            proprio = batch["proprio"].to(device)
            target_actions = batch["action_chunk"].to(device)

            h0 = pear(z_sem, proprio)
            pred_actions, aux_moe_loss = policy(h0)

            loss_act = F.smooth_l1_loss(pred_actions, target_actions)
            accel = pred_actions[:, 2:, :] - 2 * pred_actions[:, 1:-1, :] + pred_actions[:, :-2, :]
            loss_smooth = torch.mean(accel ** 2)

            loss = 0.5 * loss_distill + 1.0 * loss_act + 0.1 * loss_smooth + 0.05 * aux_moe_loss
            if not torch.isfinite(loss):
                n_skipped += 1
                optimizer.zero_grad()
                continue
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0)
            optimizer.step()

            ep_total += loss.item()
            ep_distill += loss_distill.item()
            ep_act += loss_act.item()

        if n_skipped >= len(loader):
            raise RuntimeError('every batch had a non-finite loss - check the teacher latents (run the diagnostic cell)')
        if n_skipped:
            print(f'  [warn] skipped {n_skipped} non-finite batch(es) this epoch', flush=True)
        n_b = max(1, len(loader) - n_skipped)
        avg_total = ep_total / n_b
        print(
            f"Epoch [{epoch:02d}/{epochs:02d}] | Total: {avg_total:.4f} | "
            f"Token Distill (Cos+SL1): {ep_distill/n_b:.4f} | Action: {ep_act/n_b:.4f}",
            flush=True,
        )

        def _ckpt(lora_dir_, with_optimizer):
            ck_ = {
                "token_aligner": token_aligner.state_dict(),
                "student_proj": student_proj.state_dict(),
                "pear": pear.state_dict(),
                "policy": policy.state_dict(),
                "lora_adapter_dir": lora_dir_,
                "student_model_id": student_model_id,
                "chunk_size": chunk_size,
                "action_dim": action_dim,
                "proprio_dim": proprio_dim,
                "latent_dim": sem_dim,
                "epoch": epoch,
                "best_loss": min(best_loss, avg_total),
            }
            if with_optimizer:
                ck_["optimizer"] = optimizer.state_dict()
            return ck_

        out_dir_ = os.path.dirname(save_path)
        last_lora = os.path.join(out_dir_, "qwen3_vl_qlora_adapter_last")
        student_vlm.save_pretrained(last_lora)
        torch.save(_ckpt(last_lora, True), last_path)
        print(f"  [saved last] epoch {epoch} -> {last_path}", flush=True)
        if avg_total < best_loss:
            best_lora = os.path.join(out_dir_, "qwen3_vl_qlora_adapter")
            student_vlm.save_pretrained(best_lora)
            torch.save(_ckpt(best_lora, False), save_path)
            best_loss = avg_total
            print(f"  [saved best] epoch {epoch} (loss {best_loss:.4f}) -> {save_path}", flush=True)

    print(f"\n[Stage 2 Complete] Distilled checkpoint saved to: {save_path}", flush=True)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--resume", action="store_true")
    args, _ = parser.parse_known_args()
    train_distilled_brain(epochs=args.epochs, batch_size=args.batch_size, resume=args.resume)
