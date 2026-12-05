import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoProcessor, BitsAndBytesConfig


class PraxisTeacherModel(nn.Module):
    def __init__(self, cfg: dict):
        super().__init__()
        self.cfg = cfg["teacher"]
        self.hidden_dim = self.cfg["hidden_dim"]
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=self.cfg.get("load_in_4bit", True),
            bnb_4bit_quant_type=self.cfg.get("bnb_4bit_quant_type", "nf4"),
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        )
        self.processor = AutoProcessor.from_pretrained(self.cfg["model_id"], trust_remote_code=True)
        self.model = AutoModelForCausalLM.from_pretrained(
            self.cfg["model_id"],
            quantization_config=bnb_config,
            device_map="auto",
            trust_remote_code=True,
        )
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad = False

    @torch.no_grad()
    def extract_teacher_features(self, images, prompts):
        messages = [
            [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": f"Plan robotic manipulation: {p}"}]}]
            for p in prompts
        ]
        texts = [self.processor.apply_chat_template(m, tokenize=False, add_generation_prompt=True) for m in messages]
        inputs = self.processor(text=texts, images=images, return_tensors="pt", padding=True).to(self.model.device)
        outputs = self.model(**inputs, output_hidden_states=True)
        last_hidden = outputs.hidden_states[-1]
        pooled = last_hidden.mean(dim=1).float()
        return pooled
