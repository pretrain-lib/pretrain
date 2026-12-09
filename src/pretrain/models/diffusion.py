"""Text-to-image diffusion models built on ``diffusers``.

:class:`TextToImageModel` bundles a conditional UNet, a text encoder + tokenizer, an optional VAE
(latent diffusion) and a noise scheduler. Use it to

* build a model from scratch (``build_image_model("small")``) – pixel-space by default, so it
  trains on a single consumer GPU, or latent-space with a pretrained VAE / CLIP;
* load an existing Stable-Diffusion-style checkpoint for fine-tuning
  (``TextToImageModel.from_diffusers("stable-diffusion-v1-5/stable-diffusion-v1-5")``);
* sample images with classifier-free guidance (``model.generate(["a red cube"])``).
"""
from __future__ import annotations

import json
import math
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..tokenizers import ByteTokenizer


@dataclass
class DiffusionConfig:
    resolution: int = 64
    block_out_channels: Tuple[int, ...] = (64, 128, 256)
    layers_per_block: int = 2
    attention_head_dim: int = 8
    norm_num_groups: int = 32
    # text encoder: "native" (trained from scratch with a byte tokenizer) or a Hub CLIP id
    text_encoder: str = "native"
    text_dim: int = 256
    text_layers: int = 4
    text_heads: int = 4
    max_text_len: int = 77
    train_text_encoder: bool = True
    # latent diffusion: a Hub VAE id (e.g. "stabilityai/sd-vae-ft-mse"); None = pixel space
    vae: Optional[str] = None
    num_train_timesteps: int = 1000
    beta_schedule: str = "squaredcos_cap_v2"
    prediction_type: str = "epsilon"  # or "v_prediction"

    def to_dict(self) -> dict:
        d = asdict(self)
        d["block_out_channels"] = list(self.block_out_channels)
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "DiffusionConfig":
        known = set(cls.__dataclass_fields__)
        d = {k: v for k, v in d.items() if k in known}
        if "block_out_channels" in d:
            d["block_out_channels"] = tuple(d["block_out_channels"])
        return cls(**d)


IMAGE_PRESETS: Dict[str, dict] = {
    # pixel-space, native text encoder: trainable from scratch on one GPU
    "tiny":  dict(resolution=32, block_out_channels=(32, 64), layers_per_block=1, norm_num_groups=8,
                  text_dim=64, text_layers=2, text_heads=2, max_text_len=64),
    "small": dict(resolution=64, block_out_channels=(64, 128, 256), layers_per_block=2,
                  text_dim=256, text_layers=4, text_heads=4),
    "base":  dict(resolution=64, block_out_channels=(128, 256, 512, 512), layers_per_block=2,
                  text_dim=512, text_layers=6, text_heads=8),
    # latent-space with pretrained VAE + CLIP text encoder (downloaded from the Hub)
    "latent-small": dict(resolution=256, block_out_channels=(128, 256, 512, 512), layers_per_block=2,
                         text_encoder="openai/clip-vit-base-patch32", train_text_encoder=False,
                         vae="stabilityai/sd-vae-ft-mse", beta_schedule="scaled_linear"),
    "sd-like":      dict(resolution=512, block_out_channels=(320, 640, 1280, 1280), layers_per_block=2,
                         text_encoder="openai/clip-vit-large-patch14", train_text_encoder=False,
                         vae="stabilityai/sd-vae-ft-mse", beta_schedule="scaled_linear"),
}


def image_config(preset: str = "small", **overrides) -> DiffusionConfig:
    if preset not in IMAGE_PRESETS:
        raise ValueError(f"Unknown preset {preset!r}; choose from {list(IMAGE_PRESETS)}")
    cfg = dict(IMAGE_PRESETS[preset])
    cfg.update({k: v for k, v in overrides.items() if v is not None})
    return DiffusionConfig(**cfg)


class NativeTextEncoder(nn.Module):
    """Small bidirectional transformer over byte tokens, trained jointly with the UNet."""

    def __init__(self, vocab_size: int, dim: int, layers: int, heads: int, max_len: int):
        super().__init__()
        self.tok = nn.Embedding(vocab_size, dim)
        self.pos = nn.Parameter(torch.zeros(1, max_len, dim))
        layer = nn.TransformerEncoderLayer(dim, heads, dim * 4, dropout=0.0, activation="gelu",
                                           batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(dim)
        nn.init.normal_(self.pos, std=0.02)
        nn.init.normal_(self.tok.weight, std=0.02)

    def forward(self, input_ids: torch.Tensor, attention_mask: Optional[torch.Tensor] = None):
        x = self.tok(input_ids) + self.pos[:, : input_ids.shape[1]]
        pad = None if attention_mask is None else ~attention_mask.bool()
        x = self.encoder(x, src_key_padding_mask=pad)
        return self.norm(x)


class TextToImageModel(nn.Module):
    def __init__(self, config: DiffusionConfig, unet=None, text_encoder=None, tokenizer=None,
                 vae=None, noise_scheduler=None):
        super().__init__()
        from diffusers import AutoencoderKL, DDPMScheduler, UNet2DConditionModel

        self.config = config
        # --- text encoder ---
        if text_encoder is not None:
            self.text_encoder = text_encoder
            self.tokenizer = tokenizer
        elif config.text_encoder == "native":
            self.tokenizer = ByteTokenizer()
            self.text_encoder = NativeTextEncoder(self.tokenizer.vocab_size, config.text_dim,
                                                  config.text_layers, config.text_heads, config.max_text_len)
        else:
            from transformers import CLIPTextModel, CLIPTokenizer

            self.tokenizer = CLIPTokenizer.from_pretrained(config.text_encoder)
            self.text_encoder = CLIPTextModel.from_pretrained(config.text_encoder)
        self.is_native_text = isinstance(self.text_encoder, NativeTextEncoder)
        cross_dim = config.text_dim if self.is_native_text else self.text_encoder.config.hidden_size
        if not config.train_text_encoder:
            self.text_encoder.requires_grad_(False)
        # --- VAE ---
        if vae is not None:
            self.vae = vae
        elif config.vae:
            self.vae = AutoencoderKL.from_pretrained(config.vae)
        else:
            self.vae = None
        if self.vae is not None:
            self.vae.requires_grad_(False)
            self.vae_scale = 2 ** (len(self.vae.config.block_out_channels) - 1)
            channels = self.vae.config.latent_channels
        else:
            self.vae_scale = 1
            channels = 3
        # --- UNet ---
        if unet is not None:
            self.unet = unet
        else:
            n = len(config.block_out_channels)
            down = tuple(["CrossAttnDownBlock2D"] * (n - 1) + ["DownBlock2D"])
            up = tuple(["UpBlock2D"] + ["CrossAttnUpBlock2D"] * (n - 1))
            self.unet = UNet2DConditionModel(
                sample_size=config.resolution // self.vae_scale,
                in_channels=channels, out_channels=channels,
                block_out_channels=tuple(config.block_out_channels),
                layers_per_block=config.layers_per_block,
                down_block_types=down, up_block_types=up,
                cross_attention_dim=cross_dim,
                attention_head_dim=config.attention_head_dim,
                norm_num_groups=config.norm_num_groups,
            )
        self.noise_scheduler = noise_scheduler or DDPMScheduler(
            num_train_timesteps=config.num_train_timesteps,
            beta_schedule=config.beta_schedule,
            prediction_type=config.prediction_type,
            clip_sample=self.vae is None,
        )

    # ------------------------------------------------------------------------------
    @property
    def device(self) -> torch.device:
        return next(self.unet.parameters()).device

    def num_parameters(self, trainable_only: bool = False) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad or not trainable_only)

    def gradient_checkpointing_enable(self, **_):
        self.unet.enable_gradient_checkpointing()
        if not self.is_native_text and hasattr(self.text_encoder, "gradient_checkpointing_enable") \
                and self.config.train_text_encoder:
            self.text_encoder.gradient_checkpointing_enable()

    def tokenize(self, prompts: Sequence[str]) -> Dict[str, torch.Tensor]:
        L = self.config.max_text_len
        if self.is_native_text:
            ids = torch.full((len(prompts), L), self.tokenizer.pad_token_id, dtype=torch.long)
            mask = torch.zeros((len(prompts), L), dtype=torch.long)
            for i, p in enumerate(prompts):
                t = ([self.tokenizer.bos_token_id] + self.tokenizer.encode(p))[: L]
                ids[i, : len(t)] = torch.tensor(t)
                mask[i, : len(t)] = 1
            return {"input_ids": ids, "attention_mask": mask}
        max_len = min(L, getattr(self.tokenizer, "model_max_length", L))
        enc = self.tokenizer(list(prompts), padding="max_length", max_length=max_len,
                             truncation=True, return_tensors="pt")
        return {"input_ids": enc["input_ids"]}

    def encode_prompts(self, prompts: Sequence[str]) -> torch.Tensor:
        tok = {k: v.to(self.device) for k, v in self.tokenize(prompts).items()}
        if self.is_native_text:
            return self.text_encoder(tok["input_ids"], tok.get("attention_mask"))
        return self.text_encoder(tok["input_ids"])[0]

    @torch.no_grad()
    def encode_images(self, pixel_values: torch.Tensor) -> torch.Tensor:
        if self.vae is None:
            return pixel_values
        vae_dtype = next(self.vae.parameters()).dtype
        lat = self.vae.encode(pixel_values.to(vae_dtype)).latent_dist.sample()
        shift = getattr(self.vae.config, "shift_factor", None) or 0.0
        return ((lat - shift) * self.vae.config.scaling_factor).to(pixel_values.dtype)

    @torch.no_grad()
    def decode_latents(self, latents: torch.Tensor) -> torch.Tensor:
        if self.vae is None:
            return latents
        shift = getattr(self.vae.config, "shift_factor", None) or 0.0
        vae_dtype = next(self.vae.parameters()).dtype
        return self.vae.decode((latents / self.vae.config.scaling_factor + shift).to(vae_dtype)).sample

    # ------------------------------------------------------------------------------
    def training_loss(self, pixel_values: torch.Tensor, prompts: Sequence[str],
                      cond_dropout: float = 0.1, snr_gamma: Optional[float] = 5.0,
                      noise_offset: float = 0.0) -> torch.Tensor:
        """Denoising loss for a batch of images in ``[-1, 1]`` and their captions.

        ``cond_dropout`` randomly blanks captions so classifier-free guidance works at
        sampling time. ``snr_gamma`` enables Min-SNR loss weighting (faster convergence).
        """
        prompts = [("" if np.random.rand() < cond_dropout else p) for p in prompts]
        latents = self.encode_images(pixel_values)
        noise = torch.randn_like(latents)
        if noise_offset:
            noise = noise + noise_offset * torch.randn(latents.shape[0], latents.shape[1], 1, 1,
                                                       device=latents.device, dtype=latents.dtype)
        bsz = latents.shape[0]
        sched = self.noise_scheduler
        t = torch.randint(0, sched.config.num_train_timesteps, (bsz,), device=latents.device).long()
        noisy = sched.add_noise(latents, noise, t)
        cond = self.encode_prompts(prompts)
        pred = self.unet(noisy, t, encoder_hidden_states=cond.to(noisy.dtype)).sample
        if sched.config.prediction_type == "v_prediction":
            target = sched.get_velocity(latents, noise, t)
        else:
            target = noise
        if snr_gamma is None:
            return F.mse_loss(pred.float(), target.float())
        from diffusers.training_utils import compute_snr

        snr = compute_snr(sched, t)
        w = torch.stack([snr, snr_gamma * torch.ones_like(snr)], dim=1).min(dim=1)[0]
        w = w / snr if sched.config.prediction_type == "epsilon" else w / (snr + 1)
        loss = F.mse_loss(pred.float(), target.float(), reduction="none").mean(dim=[1, 2, 3])
        return (loss * w).mean()

    def forward(self, pixel_values, prompts, **kw):
        return {"loss": self.training_loss(pixel_values, prompts, **kw)}

    # ------------------------------------------------------------------------------
    @torch.no_grad()
    def generate(self, prompts: Union[str, Sequence[str]], num_inference_steps: int = 50,
                 guidance_scale: float = 5.0, height: Optional[int] = None, width: Optional[int] = None,
                 seed: Optional[int] = None, negative_prompt: str = "", progress: bool = True,
                 output_type: str = "pil"):
        """Sample images with DDIM + classifier-free guidance. Returns PIL images (or a tensor)."""
        from diffusers import DDIMScheduler
        from tqdm.auto import tqdm

        if isinstance(prompts, str):
            prompts = [prompts]
        was_training = self.training
        self.eval()
        h = (height or self.config.resolution) // self.vae_scale
        w = (width or self.config.resolution) // self.vae_scale
        sched = DDIMScheduler.from_config(self.noise_scheduler.config)
        sched.set_timesteps(num_inference_steps)
        dtype = next(self.unet.parameters()).dtype
        g = torch.Generator(device="cpu").manual_seed(seed) if seed is not None else None
        ch = self.unet.config.in_channels
        x = torch.randn((len(prompts), ch, h, w), generator=g).to(self.device, dtype) * sched.init_noise_sigma
        cond = self.encode_prompts(prompts).to(dtype)
        uncond = self.encode_prompts([negative_prompt] * len(prompts)).to(dtype)
        ctx = torch.cat([uncond, cond])
        for t in tqdm(sched.timesteps, desc="sampling", disable=not progress, leave=False):
            inp = sched.scale_model_input(torch.cat([x, x]), t)
            eps = self.unet(inp, t, encoder_hidden_states=ctx).sample
            e_u, e_c = eps.chunk(2)
            eps = e_u + guidance_scale * (e_c - e_u)
            x = sched.step(eps, t, x).prev_sample
        images = self.decode_latents(x).float().clamp(-1, 1)
        if was_training:
            self.train()
        if output_type == "pt":
            return (images + 1) / 2
        from PIL import Image

        arr = ((images + 1) * 127.5).round().byte().permute(0, 2, 3, 1).cpu().numpy()
        return [Image.fromarray(a) for a in arr]

    # ------------------------------------------------------------------------------
    def save_pretrained(self, path: Union[str, os.PathLike], dtype=None) -> Path:
        """Save as a folder: ``unet/``, ``scheduler/``, text encoder, VAE and ``pretrain_config.json``."""
        from ..formats import save_state_dict

        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        self.unet.save_pretrained(str(path / "unet"))
        self.noise_scheduler.save_pretrained(str(path / "scheduler"))
        if self.is_native_text:
            save_state_dict(self.text_encoder.state_dict(), path / "text_encoder" / "model.safetensors", dtype=dtype)
        else:
            self.text_encoder.save_pretrained(str(path / "text_encoder"))
            self.tokenizer.save_pretrained(str(path / "tokenizer"))
        if self.vae is not None:
            self.vae.save_pretrained(str(path / "vae"))
        cfg = self.config.to_dict()
        cfg["pretrain_model_type"] = "image"
        (path / "pretrain_config.json").write_text(json.dumps(cfg, indent=2))
        return path

    @classmethod
    def from_pretrained(cls, path: Union[str, os.PathLike], device="cpu", dtype=None) -> "TextToImageModel":
        """Load a folder written by :meth:`save_pretrained` or any diffusers SD-style repo/folder."""
        from diffusers import AutoencoderKL, DDPMScheduler, UNet2DConditionModel

        from ..hub import resolve_model_path

        p = resolve_model_path(path) or Path(str(path))
        if not (p / "pretrain_config.json").exists():
            return cls.from_diffusers(str(path), device=device, dtype=dtype)
        cfg = DiffusionConfig.from_dict(json.loads((p / "pretrain_config.json").read_text()))
        unet = UNet2DConditionModel.from_pretrained(str(p / "unet"))
        sched = DDPMScheduler.from_pretrained(str(p / "scheduler"))
        vae = AutoencoderKL.from_pretrained(str(p / "vae")) if (p / "vae").exists() else None
        if cfg.text_encoder == "native":
            from ..formats import load_state_dict

            model = cls(cfg, unet=unet, vae=vae, noise_scheduler=sched)
            model.text_encoder.load_state_dict(load_state_dict(p / "text_encoder" / "model.safetensors"))
        else:
            from transformers import CLIPTextModel, CLIPTokenizer

            te = CLIPTextModel.from_pretrained(str(p / "text_encoder"))
            tok = CLIPTokenizer.from_pretrained(str(p / "tokenizer"))
            model = cls(cfg, unet=unet, text_encoder=te, tokenizer=tok, vae=vae, noise_scheduler=sched)
        if dtype is not None:
            from ..utils import to_dtype
            model = model.to(to_dtype(dtype))
        return model.to(device)

    @classmethod
    def from_diffusers(cls, model_id: str, device="cpu", dtype=None, revision: Optional[str] = None,
                       **kwargs) -> "TextToImageModel":
        """Load the UNet, VAE, CLIP text encoder and scheduler of a Stable-Diffusion-style model."""
        from diffusers import AutoencoderKL, DDPMScheduler, UNet2DConditionModel
        from transformers import CLIPTextModel, CLIPTokenizer

        kw = dict(revision=revision, **kwargs)
        unet = UNet2DConditionModel.from_pretrained(model_id, subfolder="unet", **kw)
        vae = AutoencoderKL.from_pretrained(model_id, subfolder="vae", **kw)
        te = CLIPTextModel.from_pretrained(model_id, subfolder="text_encoder", **kw)
        tok = CLIPTokenizer.from_pretrained(model_id, subfolder="tokenizer", **kw)
        sched = DDPMScheduler.from_pretrained(model_id, subfolder="scheduler", **kw)
        res = unet.config.sample_size * 2 ** (len(vae.config.block_out_channels) - 1)
        cfg = DiffusionConfig(
            resolution=res, block_out_channels=tuple(unet.config.block_out_channels),
            layers_per_block=unet.config.layers_per_block, text_encoder=model_id,
            train_text_encoder=False, vae=model_id, num_train_timesteps=sched.config.num_train_timesteps,
            beta_schedule=sched.config.beta_schedule, prediction_type=sched.config.prediction_type,
        )
        model = cls(cfg, unet=unet, text_encoder=te, tokenizer=tok, vae=vae, noise_scheduler=sched)
        if dtype is not None:
            from ..utils import to_dtype
            model = model.to(to_dtype(dtype))
        return model.to(device)

    def to_pipeline(self):
        """Wrap as a ``diffusers.StableDiffusionPipeline`` (latent models with a CLIP text encoder)."""
        if self.vae is None or self.is_native_text:
            raise ValueError("to_pipeline() needs a VAE and a CLIP text encoder; use model.generate() instead")
        from diffusers import DDIMScheduler, StableDiffusionPipeline

        return StableDiffusionPipeline(
            vae=self.vae, text_encoder=self.text_encoder, tokenizer=self.tokenizer, unet=self.unet,
            scheduler=DDIMScheduler.from_config(self.noise_scheduler.config),
            safety_checker=None, feature_extractor=None, requires_safety_checker=False,
        )


def build_image_model(preset: str = "small", **overrides) -> TextToImageModel:
    """Create a randomly initialised text-to-image model from a preset in :data:`IMAGE_PRESETS`."""
    return TextToImageModel(image_config(preset, **overrides))
