import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training


class Qwen3VLStudentBackbone(nn.Module):
    def __init__(self, cfg: dict):
        super().__init__()
        s_cfg = cfg["student"]
        t_dim = cfg["teacher"]["hidden_dim"]
        self.hidden_dim = s_cfg["hidden_dim"]

        bnb_config = BitsAndBytesConfig(
            load_in_4bit=s_cfg.get("load_in_4bit", True),
            bnb_4bit_quant_type=s_cfg.get("bnb_4bit_quant_type", "nf4"),
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        )
        self.processor = AutoProcessor.from_pretrained(s_cfg["model_id"], trust_remote_code=True)
        base_model = AutoModelForImageTextToText.from_pretrained(
            s_cfg["model_id"],
            quantization_config=bnb_config,
            device_map="auto",
            trust_remote_code=True,
        )
        base_model = prepare_model_for_kbit_training(base_model)
        lora_cfg = LoraConfig(
            r=s_cfg["lora_rank"],
            lora_alpha=s_cfg["lora_alpha"],
            lora_dropout=s_cfg["lora_dropout"],
            target_modules=s_cfg["target_modules"],
            bias="none",
            task_type="CAUSAL_LM",
        )
        self.model = get_peft_model(base_model, lora_cfg)
        self.distill_proj = nn.Linear(self.hidden_dim, t_dim)

    def forward(self, images, prompts):
        messages = [
            [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": p}]}]
            for p in prompts
        ]
        texts = [self.processor.apply_chat_template(m, tokenize=False, add_generation_prompt=True) for m in messages]
        inputs = self.processor(text=texts, images=images, return_tensors="pt", padding=True).to(self.model.device)
        outputs = self.model(**inputs, output_hidden_states=True)
        student_feat = outputs.hidden_states[-1].mean(dim=1).float()
        return student_feat

    def compute_distill_loss(self, student_feat, teacher_feat):
        proj_feat = self.distill_proj(student_feat)
        cos_loss = 1.0 - F.cosine_similarity(proj_feat, teacher_feat.to(proj_feat.device), dim=-1).mean()
        mse_loss = F.mse_loss(proj_feat, teacher_feat.to(proj_feat.device))
        return 0.5 * cos_loss + 0.5 * mse_loss


class LightweightVisionBackbone(nn.Module):
    def __init__(self, out_dim=512):
        super().__init__()
        self.hidden_dim = out_dim
        self.net = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=5, stride=2, padding=2),
            nn.GELU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.GELU(),
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1),
            nn.GELU(),
            nn.AdaptiveAvgPool2d((4, 4)),
            nn.Flatten(),
            nn.Linear(128 * 16, out_dim),
            nn.LayerNorm(out_dim),
        )
        self.task_emb = nn.Embedding(8, out_dim)

    def forward(self, rgb_tensor, task_ids):
        vis = self.net(rgb_tensor)
        txt = self.task_emb(task_ids)
        return vis + txt
