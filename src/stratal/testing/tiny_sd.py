# pyright: basic, reportMissingImports=false
# PyTorch, diffusers and transformers are installed only in the GPU image.
"""A tiny Stable Diffusion pipeline saved where ``models pull`` would put ``sd-1.5`` (M14 tests).

A UNet, VAE and text encoder built from small configs with random weights (a few MB each),
the real pulled tokenizer and scheduler config, saved as an ``fp16`` variant with the
catalog's stamp, so the ``generate`` stage loads it exactly as it loads SD 1.5 and nothing
is downloaded. Its images are noise; the tests check everything around them.
"""

import json
from pathlib import Path

from stratal.pretrained.catalog import STAMP, get_model


def save_tiny_sd(folder: Path, real: Path) -> Path:
    """Build and save the pipeline in ``folder``; ``real`` is the pulled SD 1.5's folder."""
    import torch
    from diffusers import (
        AutoencoderKL,
        DDPMScheduler,
        StableDiffusionPipeline,
        UNet2DConditionModel,
    )
    from transformers import CLIPTextConfig, CLIPTextModel, CLIPTokenizer

    folder.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(0)
    tokenizer = CLIPTokenizer.from_pretrained(real / "tokenizer")
    text = CLIPTextModel(
        CLIPTextConfig(
            vocab_size=len(tokenizer),
            hidden_size=32,
            intermediate_size=37,
            num_attention_heads=4,
            num_hidden_layers=2,
            max_position_embeddings=77,
            bos_token_id=tokenizer.bos_token_id,
            eos_token_id=tokenizer.eos_token_id,
            pad_token_id=tokenizer.pad_token_id,
        )
    )
    unet = UNet2DConditionModel(
        sample_size=64,
        in_channels=4,
        out_channels=4,
        block_out_channels=(32, 64),
        layers_per_block=1,
        down_block_types=("DownBlock2D", "CrossAttnDownBlock2D"),
        up_block_types=("CrossAttnUpBlock2D", "UpBlock2D"),
        cross_attention_dim=32,
    )
    vae = AutoencoderKL(
        in_channels=3,
        out_channels=3,
        block_out_channels=(32, 32, 32, 32),
        down_block_types=("DownEncoderBlock2D",) * 4,
        up_block_types=("UpDecoderBlock2D",) * 4,
        latent_channels=4,
        layers_per_block=1,
    )
    pipe = StableDiffusionPipeline(
        vae=vae,
        text_encoder=text,
        tokenizer=tokenizer,
        unet=unet,
        scheduler=DDPMScheduler.from_pretrained(real / "scheduler"),
        safety_checker=None,
        feature_extractor=None,
        requires_safety_checker=False,
    )
    pipe.to(torch.float16).save_pretrained(folder, variant="fp16", safe_serialization=True)
    (folder / STAMP).write_text(json.dumps({"name": get_model("sd-1.5").name}), encoding="utf-8")
    return folder
