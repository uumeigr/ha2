import os
import re
import sys
import gc
import json
import math
import glob
import shutil
import subprocess
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from safetensors.torch import save_file, load_file

os.environ["HF_HOME"] = "/tmp/hf_cache"
os.environ["HF_XET_HIGH_PERFORMANCE"] = "1"
os.environ["MUJOCO_GL"] = "egl"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

from huggingface_hub import login, snapshot_download, hf_hub_download
try:
    from kaggle_secrets import UserSecretsClient
    login(token=UserSecretsClient().get_secret("HF_TOKEN"))
except Exception:
    pass

oss_dir = "/tmp/praxis-1-oss"
if not os.path.exists(oss_dir):
    subprocess.run(["git", "clone", "https://github.com/runwayml/praxis-1-oss.git", oss_dir], check=True)

try:
    import praxis, bitsandbytes, safetensors
except ImportError:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-deps", "-e", oss_dir], check=True)
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "safetensors", "bitsandbytes", "accelerate"], check=True)

sys.path.insert(0, oss_dir)
sys.path.append("/kaggle/working/robot_brain")

import bitsandbytes as bnb
import bitsandbytes.functional as bnb_F
from transformers import AutoModel, AutoProcessor
from praxis.checkpoint import load_config
from praxis.model import PraxisPolicy

import praxis.layers as _pl
def _t4_sdpa_attention(q, k, v, block_mask=None, score_mod=None, scale=None, enable_gqa=False, **kwargs):
    # q: [B, Hq, S, D], k/v: [B, Hkv, S_kv, D]. Rebuild the flex BlockMask as a dense bool mask.
    attn_mask = None
    if block_mask is not None and hasattr(block_mask, "mask_mod"):
        q_len, kv_len = q.shape[2], k.shape[2]
        md = block_mask.kv_num_blocks.device  # the mask's tags live where the mask was built
        q_idx = torch.arange(q_len, device=md).view(1, 1, q_len, 1)
        kv_idx = torch.arange(kv_len, device=md).view(1, 1, 1, kv_len)
        b_idx = torch.zeros((1, 1, 1, 1), dtype=torch.long, device=md)
        h_idx = torch.zeros((1, 1, 1, 1), dtype=torch.long, device=md)
        attn_mask = block_mask.mask_mod(b_idx, h_idx, q_idx, kv_idx).to(q.device)
    if enable_gqa and q.shape[1] != k.shape[1]:
        rep = q.shape[1] // k.shape[1]
        k = k.repeat_interleave(rep, dim=1)
        v = v.repeat_interleave(rep, dim=1)
    return F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, scale=scale)

# Attention.forward reads the module globals below. The old patch set _pl.attention,
# which nothing reads, so the compiled FlexAttention (Triton) kernel was still used.
_pl._compiled_flex_attention = _t4_sdpa_attention
_pl._compiled_flex_attention_dynamic = _t4_sdpa_attention

# --- T4 grouped_mm fallback ---
def _grouped_mm_loop(a, b, offs, *args, **kwargs):
    # a: [M, K] rows sorted by expert, b: [E, K, N], offs: [E] cumulative end row of each expert
    out = a.new_empty(a.shape[0], b.shape[-1])
    start = 0
    for e, end in enumerate(offs.tolist()):
        if end > start:
            out[start:end] = a[start:end] @ b[e]
        start = end
    return out

def _install_grouped_mm_fallback():
    try:
        _a = torch.randn(8, 16, device="cuda:0", dtype=torch.float16)
        _b = torch.randn(2, 16, 8, device="cuda:0", dtype=torch.float16)
        _o = torch.tensor([4, 8], device="cuda:0", dtype=torch.int32)
        torch._grouped_mm(_a, _b, _o)
        print("[T4 patch] torch._grouped_mm works natively", flush=True)
    except Exception as e:
        torch._grouped_mm = _grouped_mm_loop
        print(f"[T4 patch] torch._grouped_mm unavailable ({type(e).__name__}); using per-expert loop", flush=True)

_install_grouped_mm_fallback()

# The native grouped GEMM and Praxis's Triton MoE dispatch/combine kernels target newer GPUs;
# on the T4 the call crashed with "illegal memory access". Use plain PyTorch ops instead.
torch._grouped_mm = _grouped_mm_loop
_pl._can_fuse_chunked_moe = lambda *a, **k: False
def _expert_swiglu_eager(gate_up):
    g, u = gate_up.chunk(2, dim=-1)
    return F.silu(g) * u
_pl._expert_swiglu = _expert_swiglu_eager
print("[T4 patch] forcing per-expert loop for torch._grouped_mm + eager MoE dispatch/swiglu", flush=True)

# Praxis's fused Triton kernels (rope, norm, gate, shared-expert silu*mul, ...) are tuned for newer GPUs.
# Force the documented eager fallbacks (explicit False overrides the auto-selection).
for _flag in ("FUSED_ROPE", "FUSED_ROPE_QK_NORM", "FUSED_NORM", "FUSED_GATE",
              "ROUTER_F32", "ROUTER_FUSED", "SHARED_SILU_MUL", "FUSED_MOD_NORM"):
    if hasattr(_pl, _flag):
        setattr(_pl, _flag, False)
    else:
        print(f"[T4 patch] note: praxis.layers has no flag {_flag}", flush=True)
print("[T4 patch] fused Triton kernels disabled (eager PyTorch ops)", flush=True)

from praxis.vae import Autoencoder as WanAutoencoder
from envs.tabletop_gym_env import HomeTabletopEnv


class QuantizedMoEBank(nn.Module):
    """Stores 3D routed MoE expert weights [E, D1, D2] in 4-bit NF4 and dequantizes on-the-fly in float16."""
    def __init__(self, orig_module: nn.Module, param_attr: str, fp16_tensor: torch.Tensor, device: str, hook_module: nn.Module = None):
        super().__init__()
        self.orig_module = orig_module
        self.hook_module = hook_module if hook_module is not None else orig_module
        self.param_attr = param_attr
        self.orig_shape = fp16_tensor.shape
        q_data, q_state = bnb_F.quantize_4bit(fp16_tensor.to(device, dtype=torch.float16), quant_type="nf4", compress_statistics=True)
        self.register_buffer("q_data", q_data)
        self.q_state = q_state

    def attach(self):
        def _pre_hook(mod, inp):
            w_dequant = bnb_F.dequantize_4bit(self.q_data, self.q_state).view(self.orig_shape)
            setattr(self.orig_module, self.param_attr, nn.Parameter(w_dequant, requires_grad=False))
        def _post_hook(mod, inp, out):
            if hasattr(self.orig_module, self.param_attr):
                delattr(self.orig_module, self.param_attr)
        self.hook_module.register_forward_pre_hook(_pre_hook)
        self.hook_module.register_forward_hook(_post_hook)


def replace_linear_with_nf4(module: nn.Module):
    for name, child in list(module.named_children()):
        if isinstance(child, nn.Linear) and name != "router":
            lin4 = bnb.nn.Linear4bit(
                child.in_features,
                child.out_features,
                bias=child.bias is not None,
                compute_dtype=torch.float16,
                compress_statistics=True,
                quant_type="nf4",
            )
            setattr(module, name, lin4)
        else:
            replace_linear_with_nf4(child)


def load_praxis_encoder_nf4(repo_id: str = "runwayml/praxis-1-yam"):
    print(f"[Praxis Loader] Downloading {repo_id} shards to /tmp/hf_cache...", flush=True)
    ckpt_dir = snapshot_download(repo_id=repo_id, cache_dir="/tmp/hf_cache", local_files_only=os.path.exists("/tmp/hf_cache/models--runwayml--praxis-1-yam"))
    config = load_config(ckpt_dir)
    config["backbone"]["encoder"]["attention_backend"] = "triton"

    print("[Praxis Loader] Quantizing encoder to 4-bit NF4 (float16) across T4 x2...", flush=True)
    with torch.device("meta"):
        full_policy = PraxisPolicy.from_config(config)
    encoder = full_policy.backbone.encoder
    del full_policy

    replace_linear_with_nf4(encoder)

    shard_files = sorted(glob.glob(os.path.join(ckpt_dir, "*.safetensors")))
    encoder_sd = {}
    for sf in shard_files:
        sd = load_file(sf, device="cpu")
        for k, v in sd.items():
            if k.startswith("backbone.encoder."):
                encoder_sd[k[len("backbone.encoder."):]] = v
        del sd
        gc.collect()

    for name, param in list(encoder.named_parameters()):
        target_dev = "cuda:0"
        m = re.search(r"blocks\.(\d+)", name)
        if m and int(m.group(1)) >= 6:
            target_dev = "cuda:1"

        w_tensor = encoder_sd.get(name, torch.zeros(param.shape, dtype=torch.float16))
        if "." in name:
            parent_name, attr_name = name.rsplit(".", 1)
            target_mod = encoder.get_submodule(parent_name)
        else:
            attr_name = name
            target_mod = encoder

        if isinstance(param, bnb.nn.Params4bit):
            new_p = bnb.nn.Params4bit(
                w_tensor.to(torch.float16),
                requires_grad=False,
                compress_statistics=True,
                quant_type="nf4",
            ).to(target_dev)
            setattr(target_mod, attr_name, new_p)
        elif w_tensor.numel() > 50_000_000:
            if hasattr(target_mod, attr_name):
                delattr(target_mod, attr_name)
            _pn = name.rsplit(".", 2)
            hook_mod = encoder.get_submodule(_pn[0]) if len(_pn) == 3 else target_mod
            q_bank = QuantizedMoEBank(target_mod, attr_name, w_tensor, target_dev, hook_module=hook_mod)
            q_bank.attach()
            encoder.add_module(f"_nf4_bank_{name.replace('.', '_')}", q_bank)
        else:
            setattr(target_mod, attr_name, nn.Parameter(w_tensor.to(target_dev, dtype=torch.float16), requires_grad=False))

    for name, buf in list(encoder.named_buffers()):
        if "_nf4_bank_" in name:
            continue
        b_tensor = encoder_sd.get(name, torch.zeros(buf.shape, dtype=torch.float16))
        if "." in name:
            parent_name, attr_name = name.rsplit(".", 1)
            target_mod = encoder.get_submodule(parent_name)
        else:
            attr_name = name
            target_mod = encoder
        _bm = re.search(r"blocks\.(\d+)", name)
        _bdev = "cuda:1" if (_bm and int(_bm.group(1)) >= 6) else "cuda:0"
        target_mod.register_buffer(attr_name, b_tensor.to(_bdev, dtype=torch.float16))

    del encoder_sd
    gc.collect()

    if hasattr(encoder, "core") and hasattr(encoder.core, "blocks"):
        def _to_cuda1(mod, args):
            return tuple(a.to("cuda:1") if torch.is_tensor(a) else a for a in args)
        def _to_cuda0(mod, args, out):
            return tuple(o.to("cuda:0") if torch.is_tensor(o) else o for o in out) if isinstance(out, tuple) else (out.to("cuda:0") if torch.is_tensor(out) else out)
        encoder.core.blocks.register_forward_pre_hook(_to_cuda1)
        encoder.core.blocks[-1].register_forward_hook(_to_cuda0)

    if hasattr(encoder, "core") and hasattr(encoder.core, "block_forward"):
        _core = encoder.core
        _orig_block_forward = _core.block_forward
        def _mv(o, dev):
            if torch.is_tensor(o):
                return o.to(dev)
            if isinstance(o, tuple):
                return tuple(_mv(t, dev) for t in o)
            if isinstance(o, list):
                return [_mv(t, dev) for t in o]
            return o
        def _block_forward_multi_gpu(i, x, rope, x_mod=None, block_mask=None, kv=None):
            dev = "cuda:1" if i >= 6 else "cuda:0"
            return _orig_block_forward(i, _mv(x, dev), _mv(rope, dev), _mv(x_mod, dev), block_mask, kv)
        _core.block_forward = _block_forward_multi_gpu

    print("[Praxis Loader] Encoder quantized to 4-bit NF4 across T4 x2!", flush=True)
    return encoder.eval(), config


def load_wan_vae_and_text_encoder():
    print("[Aux Loaders] Loading Wan2.2_VAE.pth & Qwen/Qwen3.5-2B...", flush=True)
    vae_path = hf_hub_download(
        repo_id="Wan-AI/Wan2.2-TI2V-5B",
        filename="Wan2.2_VAE.pth",
        cache_dir="/tmp/hf_cache",
    )
    vae = WanAutoencoder.from_pretrained(vae_path, device="cuda:1").eval()
    txt_proc = AutoProcessor.from_pretrained("Qwen/Qwen3.5-2B", cache_dir="/tmp/hf_cache", trust_remote_code=True)
    txt_mod = AutoModel.from_pretrained(
        "Qwen/Qwen3.5-2B",
        dtype=torch.float16,
        device_map={"": "cuda:1"},
        cache_dir="/tmp/hf_cache",
        trust_remote_code=True,
    ).eval()
    return vae, txt_proc, txt_mod


def pool_spatiotemporal_tokens(hidden: torch.Tensor, target_tokens: int = 16, target_dim: int = 3072) -> torch.Tensor:
    h = hidden.detach().float()
    if h.ndim == 2:
        h = h.unsqueeze(0)
    h_pooled = F.adaptive_avg_pool1d(h.transpose(1, 2), target_tokens).transpose(1, 2)
    d_cur = h_pooled.shape[-1]
    if d_cur > target_dim:
        h_pooled = h_pooled[:, :, :target_dim]
    elif d_cur < target_dim:
        pad = torch.zeros(1, target_tokens, target_dim - d_cur, device=h_pooled.device)
        h_pooled = torch.cat([h_pooled, pad], dim=-1)
    return h_pooled.squeeze(0).cpu()


@torch.no_grad()
def main(
    num_episodes: int = 20,
    chunk_size: int = 16,
    noise_level: float = 0.25,
    out_dir: str = "/kaggle/working/robot_dataset",
    teacher_latent_file: str = "/kaggle/working/teacher_latents.safetensors",
):
    os.makedirs(os.path.join(out_dir, "images"), exist_ok=True)

    print(f"[Stage 1] Collecting {num_episodes} MuJoCo tabletop trajectories...", flush=True)
    env = HomeTabletopEnv()
    raw_episodes = env.collect_expert_demos(num_episodes=num_episodes)
    if hasattr(env, "renderer"):
        env.renderer.close()
    del env
    gc.collect()

    encoder, config = load_praxis_encoder_nf4("runwayml/praxis-1-yam")
    vae, txt_proc, txt_mod = load_wan_vae_and_text_encoder()

    tile_h = config.get("video", {}).get("tile_height", 256)
    tile_w = config.get("video", {}).get("tile_width", 416)
    n_tiles = config.get("video", {}).get("num_tiles", 3)

    proprio_list, action_list, teacher_tokens_list, meta_list = [], [], [], []
    step_idx = 0
    gen = torch.Generator(device="cuda:0").manual_seed(42)
    text_cache = {}
    for _ep in raw_episodes:
        _ins = str(_ep.get("prompt", _ep.get("instruction", _ep.get("task", "Pick up the red water cup from the table")))).rstrip(".")
        if _ins not in text_cache:
            _tok = txt_proc.tokenizer(_ins, return_tensors="pt", padding="max_length", max_length=32, truncation=True).to("cuda:1")
            text_cache[_ins] = txt_mod(**_tok, output_hidden_states=True).hidden_states[-3].to("cuda:0", dtype=torch.float16)
    print(f"[Stage 1] Cached text embeddings for {len(text_cache)} instruction(s); freeing the text encoder from GPU 1", flush=True)
    txt_mod = None
    gc.collect()
    for _d in range(torch.cuda.device_count()):
        with torch.cuda.device(_d):
            torch.cuda.empty_cache()
    print(f"[Stage 1] GPU 1 memory in use after freeing: {torch.cuda.memory_allocated(1) / 2**30:.1f} GiB", flush=True)

    for ep in raw_episodes:
        imgs = np.asarray(ep.get("rgb", ep.get("image", ep.get("img"))))
        proprio_seq = np.asarray(ep.get("proprio", ep.get("qpos", ep.get("state"))), dtype=np.float32)
        act_seq = np.asarray(ep.get("action_chunk", ep.get("actions")), dtype=np.float32)
        instruction = str(ep.get("prompt", ep.get("instruction", ep.get("task", "Pick up the red water cup from the table")))).rstrip(".")

        if instruction not in text_cache:
            tok = txt_proc.tokenizer(instruction, return_tensors="pt", padding="max_length", max_length=32, truncation=True).to("cuda:1")
            out_txt = txt_mod(**tok, output_hidden_states=True)
            text_cache[instruction] = out_txt.hidden_states[-3].to("cuda:0", dtype=torch.float16)

        text_emb = text_cache[instruction]

        T = len(proprio_seq)
        side = math.isqrt((imgs.size // T) // 3)
        imgs = imgs.reshape(T, side, side, 3)
        if imgs.dtype != np.uint8:
            imgs = (np.clip(imgs, 0, 1) * 255).astype(np.uint8) if imgs.max() <= 1.0 else imgs.astype(np.uint8)

        proprio_seq = proprio_seq.reshape(T, proprio_seq.shape[-1])
        action_dim = act_seq.shape[-1]
        if act_seq.ndim == 2:
            padded = np.concatenate([act_seq, np.repeat(act_seq[-1:], chunk_size, axis=0)], axis=0)
            act_chunks = np.stack([padded[t : t + chunk_size] for t in range(T)], axis=0)
        else:
            act_chunks = act_seq.reshape(T, -1, action_dim)
        actual_chunk = act_chunks.shape.__getitem__(1)

        for t in range(0, T, 4):
            curr_img = imgs[t]
            fut_indices = [min(t + int(round(i * actual_chunk / 24.0)), T - 1) for i in range(25)]
            fut_frames = np.stack([imgs[fi] for fi in fut_indices], axis=0)

            curr_t = torch.from_numpy(curr_img).permute(2, 0, 1).unsqueeze(0).unsqueeze(2).to("cuda:1", dtype=torch.float16) / 255.0
            curr_tile = F.interpolate(curr_t.squeeze(2), size=(tile_h, tile_w), mode="bilinear", align_corners=False).unsqueeze(2)
            anchor_canvas = curr_tile.repeat(1, 1, 1, 1, n_tiles)

            fut_t = torch.from_numpy(fut_frames).permute(3, 0, 1, 2).unsqueeze(0).to("cuda:1", dtype=torch.float16) / 255.0
            fut_resized = F.interpolate(fut_t.squeeze(0).permute(1, 0, 2, 3), size=(tile_h, tile_w), mode="bilinear", align_corners=False)
            fut_canvas = fut_resized.permute(1, 0, 2, 3).unsqueeze(0).repeat(1, 1, 1, 1, n_tiles)

            anchor_lat = vae.encode_eager(anchor_canvas).to("cuda:0", dtype=torch.float16)
            fut_lat = vae.encode_eager(fut_canvas)[:, :, 1:7].to("cuda:0", dtype=torch.float16)

            noise = torch.randn(fut_lat.shape, generator=gen, device="cuda:0", dtype=torch.float16)
            noised_fut_lat = (1.0 - noise_level) * fut_lat + noise_level * noise
            t_vec = torch.tensor([[noise_level]], device="cuda:0", dtype=torch.float32)

            _, tap_out = encoder.forward_chunk_causal(
                text=text_emb.clone(),
                anchor=anchor_lat,
                clean=None,
                noised=noised_fut_lat,
                timesteps=t_vec,
            )
            mid_late_hidden = tap_out.taps[-2] if len(tap_out.taps) >= 2 else tap_out.taps[-1]
            if step_idx < 30 or not torch.isfinite(mid_late_hidden).all():
                _fin = {k: bool(torch.isfinite(v).all()) for k, v in {
                    "text_emb": text_emb, "anchor_lat": anchor_lat, "fut_lat": fut_lat,
                    "noised": noised_fut_lat, "hidden": mid_late_hidden}.items()}
                print(f"  [diag] sample {step_idx} t={t}: finite={_fin} | text max {text_emb.float().abs().max().item():.1f}"
                      f" | anchor max {anchor_lat.float().abs().max().item():.1f}"
                      f" | hidden max {mid_late_hidden.float().abs().max().item():.1f}", flush=True)
            if not torch.isfinite(mid_late_hidden).all():
                raise RuntimeError(f"non-finite teacher hidden states at sample {step_idx} (frame t={t}); see the [diag] line above")
            teacher_seq_3072 = pool_spatiotemporal_tokens(mid_late_hidden, target_tokens=16, target_dim=3072)

            proprio_list.append(torch.from_numpy(proprio_seq[t]))
            action_list.append(torch.from_numpy(act_chunks[t]))
            teacher_tokens_list.append(teacher_seq_3072)

            img_rel = f"images/{step_idx:05d}.jpg"
            Image.fromarray(curr_img).save(os.path.join(out_dir, img_rel), format="JPEG", quality=90)
            meta_list.append({"step_id": step_idx, "instruction": instruction, "image_file": img_rel})
            step_idx += 1

            if step_idx % 50 == 0:
                print(f"  -> Extracted {step_idx} native Praxis-1-YAM (3072-d) spatiotemporal latents...", flush=True)

    save_file({"teacher_tokens": torch.stack(teacher_tokens_list)}, teacher_latent_file)
    save_file({"proprio": torch.stack(proprio_list)}, os.path.join(out_dir, "proprio.safetensors"))
    save_file({"action_chunk": torch.stack(action_list)}, os.path.join(out_dir, "actions.safetensors"))
    with open(os.path.join(out_dir, "metadata.json"), "w") as f_m:
        json.dump(meta_list, f_m, indent=2)

    print(f"\n[Stage 1 Complete] Saved {step_idx} teacher latents to {teacher_latent_file}", flush=True)
    del encoder, vae, txt_mod
    gc.collect()
    torch.cuda.empty_cache()
    shutil.rmtree("/tmp/hf_cache", ignore_errors=True)


if __name__ == "__main__":
    main()
