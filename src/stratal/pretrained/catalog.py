"""The allow-list of pretrained models (NFR-8, ARCHITECTURE.md §8 Security).

A model can be downloaded only if it is listed here, and only the files listed
for it, each pinned to a size and a hash taken from the Hugging Face repository
at a fixed commit. Weights are safetensors only: the pickle copies some
repositories also carry (``pytorch_model.bin``, ``tf_model.h5``) are never
listed, so they can never be fetched.

Hashes: large files are stored by Hugging Face in Git LFS, whose pointer records
the SHA-256 of the content. Small files are plain git blobs, identified by git's
SHA-1 of ``"blob <size>\\0" + content``. Both are checked after download.

Adding a model is a reviewed change to this file (ADR-0009 for the captioner).

LLMs (LLM-1.1, M12 decision 2) are single 4-bit GGUF files, which Ollama builds
its model from; GGUF, like safetensors, holds tensors and metadata, no code.
"""

import json
import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, cast

from stratal.core.errors import ModelNotAllowed, ModelNotPulled

Role = Literal[
    "captioner",
    "clip",
    "llm",
    "embedding",
    "llm_base",
    "image_gen",
    "translator",
    "encoder_base",
    "vision_base",
    "seq2seq_base",
]
WEIGHT_SUFFIXES = (".safetensors", ".gguf")
"""The weight formats allowed: neither can carry code (NFR-8)."""
STAMP = "stratal-model.json"
"""Written last by a successful pull; its presence means every file was verified."""
EXTERNAL_REGISTRY_FILE = "external-registry.json"
"""Atomic mirror of approved external models under ``/data/models/`` (REG-1.6, ADR-0034 §2)."""


@dataclass(frozen=True)
class ModelFile:
    path: str
    size: int
    sha256: str | None = None
    """For Git LFS files: SHA-256 of the content."""
    git_oid: str | None = None
    """For small files: git's blob SHA-1."""


@dataclass(frozen=True)
class PretrainedModel:
    name: str
    repo_id: str
    revision: str
    """Full commit hash on the Hugging Face hub."""
    role: Role
    display: str
    """How messages name it, e.g. ``Florence-2-base``."""
    licence: str
    purpose: str
    files: tuple[ModelFile, ...]
    source_kind: str = "catalog"
    """``catalog``, ``huggingface``, ``local_folder``, or ``local_upload``."""
    family: str = ""
    """Auto-detected HF ``model_type`` or ``gguf`` for external models."""

    @property
    def total_bytes(self) -> int:
        return sum(f.size for f in self.files)

    @property
    def weights_bytes(self) -> int:
        return sum(f.size for f in self.files if f.path.endswith(WEIGHT_SUFFIXES))


def _catalog(*models: PretrainedModel) -> dict[str, PretrainedModel]:
    return {model.name: model for model in models}


def _marian(
    name: str, revision: str, display: str, purpose: str, files: tuple[ModelFile, ...]
) -> PretrainedModel:
    """A Helsinki-NLP MarianMT translation model (TRANS-1.1, M15 K3)."""
    return PretrainedModel(
        name=name,
        repo_id=f"Helsinki-NLP/{name}",
        revision=revision,
        role="translator",
        display=display,
        licence="Apache-2.0",
        purpose=purpose,
        files=files,
    )


CATALOG = _catalog(
    PretrainedModel(
        name="florence-2-base",
        repo_id="florence-community/Florence-2-base",
        revision="00921df66db728a9ceb750f5eca43e5c203a2051",
        role="captioner",
        display="Florence-2-base",
        licence="MIT",
        purpose="Default captioner (LABEL-1.1, ADR-0009): native transformers class",
        files=(
            ModelFile(
                "added_tokens.json", 22430, git_oid="45a441f0d1c61f68475ae6cb6aec35cd7d679671"
            ),
            ModelFile("config.json", 2387, git_oid="9d69359cb5bad2c0ca0346413bbe9dafd5521e8f"),
            ModelFile(
                "generation_config.json", 292, git_oid="bd4a1d37522d13285c2f753d75af4c07ca463167"
            ),
            ModelFile("merges.txt", 456318, git_oid="226b0752cac7789c48f0cb3ec53eda48b7be36cc"),
            ModelFile(
                "model.safetensors",
                463178864,
                sha256="62f3e696da74f8869a68ddb529a9b3e14eb25b21c592cb3dea6179bf944df6a0",
            ),
            ModelFile(
                "preprocessor_config.json", 603, git_oid="e7e0dbc98f7a0985ea42428925d863c19ce1b222"
            ),
            ModelFile(
                "processor_config.json", 2264, git_oid="2dace493360deb05053d62f362df1db802d03aa9"
            ),
            ModelFile(
                "special_tokens_map.json",
                146627,
                git_oid="d748fe272a81974cb735e2d1d6821bb294566849",
            ),
            ModelFile(
                "tokenizer.json", 3748144, git_oid="d03cc512bed8bc7e6012be4d5b20edb6a2d8ee3e"
            ),
            ModelFile(
                "tokenizer_config.json", 197922, git_oid="7aec00347e73f5f33f60a05aa382b4defc3931d6"
            ),
            ModelFile("vocab.json", 798293, git_oid="4ebe4bb3f3114daf2e4cc349f24873a1175a35d7"),
        ),
    ),
    PretrainedModel(
        name="clip-vit-b-32-laion2b",
        repo_id="laion/CLIP-ViT-B-32-laion2B-s34B-b79K",
        revision="1a25a446712ba5ee05982a381eed697ef9b435cf",
        role="clip",
        display="CLIP ViT-B/32",
        licence="MIT",
        purpose=(
            "Image-caption similarity (LABEL-1.3). OpenAI's own ViT-B/32 has safetensors only"
            " in unreviewed pull requests, so LAION's training of the same architecture is used"
        ),
        files=(
            ModelFile("config.json", 4355, git_oid="d26170f0026871b515cf2bd1107a3143f0530a65"),
            ModelFile("merges.txt", 524618, git_oid="80954e3a66452c700b68842dcebc85e08dd3306a"),
            ModelFile(
                "model.safetensors",
                605157884,
                sha256="74813fbcdc750f235c9784c367ca1394d2a5c25eb0aac92761752ac239db7cff",
            ),
            ModelFile(
                "preprocessor_config.json", 316, git_oid="5a12a1eb250987a4eee0e3e7d7338c4b22724be1"
            ),
            ModelFile(
                "special_tokens_map.json", 389, git_oid="9bfb42aa97dcd61e89f279ccaee988bccb4fabae"
            ),
            ModelFile(
                "tokenizer.json", 2224041, git_oid="564c0ebd5ce29c4ee4864004aee693deadd3128c"
            ),
            ModelFile(
                "tokenizer_config.json", 904, git_oid="e3e138b103e00cb9cfb2ab6ef11d96b47ddd9e04"
            ),
            ModelFile("vocab.json", 862328, git_oid="182766ce89b439768edadda342519f33802f5364"),
        ),
    ),
    PretrainedModel(
        name="blip-large",
        repo_id="Salesforce/blip-image-captioning-large",
        revision="353689b859fcf0523410b1806dace5fb46ecdf41",
        role="captioner",
        display="BLIP-large",
        licence="BSD-3-Clause",
        purpose=(
            "Comparison captioner for spike S-06. BLIP-base has safetensors only in unreviewed"
            " pull requests, so the large model is used"
        ),
        files=(
            ModelFile("config.json", 4597, git_oid="0aa1a9f9cd0404a26dd7e6f13c16eb4259939139"),
            ModelFile(
                "model.safetensors",
                1879014680,
                sha256="ebc867586b8318647dd7b75ef8e52f93f89b98ac7dcbd04d10219d33b9a68c6f",
            ),
            ModelFile(
                "preprocessor_config.json", 445, git_oid="9edc3be35940faf780eb39e0191d0b8a2b13c329"
            ),
            ModelFile(
                "special_tokens_map.json", 125, git_oid="a8b3208c2884c4efb86e49300fdd3dc877220cdf"
            ),
            ModelFile("tokenizer.json", 711396, git_oid="688882a79f44442ddc1f60d70334a7ff5df0fb47"),
            ModelFile(
                "tokenizer_config.json", 527, git_oid="3529d5f768b8b1ccc65b80b78fb43e16069109c1"
            ),
            ModelFile("vocab.txt", 231508, git_oid="fb140275c155a9c7c5a3b3e0e77a9e839594a938"),
        ),
    ),
    PretrainedModel(
        name="qwen3-1.7b-q4km",
        repo_id="unsloth/Qwen3-1.7B-GGUF",
        revision="d7f544eead698dbd1f15126ef60b45a1e1933222",
        role="llm",
        display="Qwen3-1.7B (Q4_K_M)",
        licence="Apache-2.0",
        purpose=(
            "The LLM (LLM-1.1), chosen by the owner from spike S-11 on 2026-11-27 (M12"
            " decision 1). Qwen publishes only an 8-bit GGUF, so Unsloth's 4-bit conversion of"
            " the same weights is used. SmolLM3-3B, the other candidate, was removed after S-11"
        ),
        files=(
            ModelFile(
                "Qwen3-1.7B-Q4_K_M.gguf",
                1107409472,
                sha256="b139949c5bd74937ad8ed8c8cf3d9ffb1e99c866c823204dc42c0d91fa181897",
            ),
        ),
    ),
    PretrainedModel(
        name="qwen3-1.7b",
        repo_id="Qwen/Qwen3-1.7B",
        revision="70d244cc86ccca08cf5af4e1e306ecf908b1ad5e",
        role="llm_base",
        display="Qwen3-1.7B (bf16 safetensors)",
        licence="Apache-2.0",
        purpose=(
            "The base QLoRA fine-tunes in 4-bit (LLM-5.1, M13b, approved 2026-12-02): the"
            " weights the served GGUF was made from. A GGUF file cannot be trained"
        ),
        files=(
            ModelFile("LICENSE", 11343, git_oid="6634c8cc3133b3848ec74b9f275acaaa1ea618ab"),
            ModelFile("config.json", 726, git_oid="044a86ecf7cb32238f3fae4184e55d354787edec"),
            ModelFile(
                "generation_config.json", 239, git_oid="20a8a9156fc8c3f25295ca067f61fdf120d517c5"
            ),
            ModelFile("merges.txt", 1671853, git_oid="31349551d90c7606f325fe0f11bbb8bd5fa0d7c7"),
            ModelFile(
                "model-00001-of-00002.safetensors",
                3441185608,
                sha256="169ad53ec313c3a34b06c0809216e4fc072cce444a5d4ff2b59690d064130ed5",
            ),
            ModelFile(
                "model-00002-of-00002.safetensors",
                622329984,
                sha256="912becff8d60672aa8628ef08c05898d9adf17c2ad4ae3caf99b065622fdeff9",
            ),
            ModelFile(
                "model.safetensors.index.json",
                25605,
                git_oid="986d7db875b47d21f68530f6baac038f1b297b39",
            ),
            ModelFile(
                "tokenizer.json",
                11422654,
                sha256="aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4",
            ),
            ModelFile(
                "tokenizer_config.json", 9732, git_oid="417d038a63fa3de29cfde265caedae14d1a58d92"
            ),
            ModelFile("vocab.json", 2776833, git_oid="4783fe10ac3adce15ac8f358ef5462739852c569"),
        ),
    ),
    PretrainedModel(
        name="sd-1.5",
        repo_id="stable-diffusion-v1-5/stable-diffusion-v1-5",
        revision="451f4fe16113bff5a5d2269ed5ad43b0592e9a14",
        role="image_gen",
        display="Stable Diffusion 1.5 (fp16)",
        licence="CreativeML OpenRAIL-M",
        purpose=(
            "Text-to-image and its LoRA (IMG-1.1, IMG-1.2; M14 K1, approved 2026-12-02): the"
            " diffusers folders in fp16, without the safety checker. The licence's use"
            " restrictions carry to its adapters and images"
        ),
        files=(
            ModelFile("README.md", 14461, git_oid="2a5ba19664aab2052c4ea484e737dff9aca1aa69"),
            ModelFile(
                "feature_extractor/preprocessor_config.json",
                342,
                git_oid="5294955ff7801083f720b34b55d0f1f51313c5c5",
            ),
            ModelFile("model_index.json", 541, git_oid="daf7e2e2dfc64fb437a2b44525667111b00cb9fc"),
            ModelFile(
                "scheduler/scheduler_config.json",
                308,
                git_oid="82d05b0e688d7ea94675678646c427907419346e",
            ),
            ModelFile(
                "text_encoder/config.json", 617, git_oid="4d3e873ab5086ad989f407abd50fdce66db8d657"
            ),
            ModelFile(
                "text_encoder/model.fp16.safetensors",
                246144864,
                sha256="77795e2023adcf39bc29a884661950380bd093cf0750a966d473d1718dc9ef4e",
            ),
            ModelFile(
                "tokenizer/merges.txt", 524619, git_oid="76e821f1b6f0a9709293c3b6b51ed90980b3166b"
            ),
            ModelFile(
                "tokenizer/special_tokens_map.json",
                472,
                git_oid="2c2130b544c0c5a72d5d00da071ba130a9800fb2",
            ),
            ModelFile(
                "tokenizer/tokenizer_config.json",
                806,
                git_oid="5ba7bf706515bc60487ad0e1816b4929b82542d6",
            ),
            ModelFile(
                "tokenizer/vocab.json", 1059962, git_oid="469be27c5c010538f845f518c4f5e8574c78f7c8"
            ),
            ModelFile("unet/config.json", 743, git_oid="1a02ee8abc93e840ffbcb2d68b66ccbcb74b3ab3"),
            ModelFile(
                "unet/diffusion_pytorch_model.fp16.safetensors",
                1719125304,
                sha256="c83908253f9a64d08c25fc90874c9c8aef9a329ce1ca5fb909d73b0c83d1ea21",
            ),
            ModelFile("vae/config.json", 547, git_oid="55d78924fee13e4220f24320127c5f16284e13b9"),
            ModelFile(
                "vae/diffusion_pytorch_model.fp16.safetensors",
                167335342,
                sha256="4fbcf0ebe55a0984f5a5e00d8c4521d52359af7229bb4d81890039d2aa16dd7c",
            ),
        ),
    ),
    PretrainedModel(
        name="bge-small-en-v1.5",
        repo_id="BAAI/bge-small-en-v1.5",
        revision="5c38ec7c405ec4b44b94cc5a9bb96e735b38267a",
        role="embedding",
        display="bge-small-en-v1.5",
        licence="MIT",
        purpose="Text embeddings for RAG (LLM-2.1, M12 decision 4), through sentence-transformers",
        files=(
            ModelFile(
                "1_Pooling/config.json", 190, git_oid="1da070f0993788c8851a652170ff013aa54dd519"
            ),
            ModelFile("config.json", 743, git_oid="3992bf890728a92476c700e6e657fd696eb94160"),
            ModelFile(
                "config_sentence_transformers.json",
                124,
                git_oid="dcb0c0d97d09b930d13600b1a773ddb27e441aab",
            ),
            ModelFile(
                "model.safetensors",
                133466304,
                sha256="3c9f31665447c8911517620762200d2245a2518d6e7208acc78cd9db317e21ad",
            ),
            ModelFile("modules.json", 349, git_oid="952a9b81c0bfd99800fabf352f69c7ccd46c5e43"),
            ModelFile(
                "sentence_bert_config.json", 52, git_oid="ea85692bff64b0d1917833c31ddbca8ab10f5455"
            ),
            ModelFile(
                "special_tokens_map.json", 125, git_oid="a8b3208c2884c4efb86e49300fdd3dc877220cdf"
            ),
            ModelFile("tokenizer.json", 711396, git_oid="688882a79f44442ddc1f60d70334a7ff5df0fb47"),
            ModelFile(
                "tokenizer_config.json", 366, git_oid="37fca74771bc76a8e01178ce3a6055a0995f8093"
            ),
            ModelFile("vocab.txt", 231508, git_oid="fb140275c155a9c7c5a3b3e0e77a9e839594a938"),
        ),
    ),
    # TRANS-1.1 (M15 K2, K3, approved 2026-12-11). Helsinki-NLP's main branches hold only
    # pickle; each is pinned at the commit of Hugging Face's conversion bot (SFconvertbot)
    # pull request that adds model.safetensors, the only file that differs from main.
    _marian(
        "opus-mt-en-hi",
        "43211ff5af2aad1a5da49a7017bf790346dc0eef",
        "MarianMT English→Hindi",
        "English to Hindi (TRANS-1.1), and the base TRANS-1.2 fine-tunes; refs/pr/3",
        (
            ModelFile("README.md", 2137, git_oid="fac661f56f4afb69636be7518a73ecb88ee66bd7"),
            ModelFile("config.json", 1394, git_oid="a6bedf048cef857e3e57ad9c736f5f3127aaa88a"),
            ModelFile(
                "generation_config.json", 293, git_oid="43292f5f3a8c550c2960483399b40be4d42a02c6"
            ),
            ModelFile(
                "model.safetensors",
                305801816,
                sha256="46ae1116913bce01c9d848a78f62da2bd986d728bced4dc1acd5fedf4338ac5e",
            ),
            ModelFile("source.spm", 812240, git_oid="0a43eed0013baaa1da214d0b130fe64857f13f58"),
            ModelFile("target.spm", 1067935, git_oid="97399639c880c3d992cd843e140b73395846d42f"),
            ModelFile(
                "tokenizer_config.json", 44, git_oid="88dc7c70b2f8c2167f28f4015aef40af8fe421c8"
            ),
            ModelFile("vocab.json", 2097836, git_oid="ef7f8d96f9404a50ab6cdc9d301f4fad01cf6d1e"),
        ),
    ),
    _marian(
        "opus-mt-hi-en",
        "338f1e1226738d9095c1e8b6f8931c46c0de85a4",
        "MarianMT Hindi→English",
        "Hindi to English (TRANS-1.1); refs/pr/2",
        (
            ModelFile("README.md", 901, git_oid="c43f7ac5e6b69cbd5255cd20feeb915405992693"),
            ModelFile("config.json", 1381, git_oid="e0e61a0ac17cb3e7ccc3c97871e2b41c3e40a2cf"),
            ModelFile(
                "generation_config.json", 293, git_oid="7f32d71baee96a68a6b321b66df1caac43971033"
            ),
            ModelFile(
                "model.safetensors",
                304113020,
                sha256="f09b34ffd2a8d8046b1733f0796b390c2be907effe7c6a70ed162fae9aae68c1",
            ),
            ModelFile("source.spm", 1057690, git_oid="c4a0f22f48fd0353a09b180499a7398ae4cf572a"),
            ModelFile("target.spm", 813128, git_oid="7f927d0fcabca81eefd1f08fb80e72d5db411ffd"),
            ModelFile(
                "tokenizer_config.json", 42, git_oid="ce5d84c190245f987a3bff7d24e333b592cf6484"
            ),
            ModelFile("vocab.json", 2057453, git_oid="95fd25c8b4dbe7964e24dd1057fe552face8d12b"),
        ),
    ),
    _marian(
        "opus-mt-en-dra",
        "fc575dca2dfb5de54fa693cca4e6b20f2bfc2ba1",
        "MarianMT English→Dravidian",
        "English to Kannada with the target tag >>kan<< (TRANS-1.1; also Malayalam, Tamil and"
        " Telugu, not offered); refs/pr/3",
        (
            ModelFile("README.md", 2463, git_oid="c2a3e251572f4b94eef6b79603718b1774ca0431"),
            ModelFile("config.json", 1395, git_oid="04cd2fd43f1885329d92d46c400001a6e110bf44"),
            ModelFile(
                "generation_config.json", 293, git_oid="7ea015278bcde80622d8e316569dfa4c2ef89220"
            ),
            ModelFile(
                "model.safetensors",
                307857920,
                sha256="cbe39f50866a1448a1463925c007dd737c923a21f3d7f3b4a5403bbf9859e432",
            ),
            ModelFile("source.spm", 818141, git_oid="3bf60e12c279026531c7dbf548dec6954a405099"),
            ModelFile("target.spm", 1173945, git_oid="ed8358b4ac41eb84d4899906bc330454bd2be7ff"),
            ModelFile(
                "tokenizer_config.json", 44, git_oid="a02dfb71653b4996cda5bd6f5611d6f14ca49131"
            ),
            ModelFile("vocab.json", 2344110, git_oid="b3f4f09ba8333367fe59f037694c5589be1489ab"),
        ),
    ),
    _marian(
        "opus-mt-dra-en",
        "46e64747fe130f01159c9396e86e843a5cd3a7ed",
        "MarianMT Dravidian→English",
        "Kannada to English (TRANS-1.1; the model also reads Malayalam, Tamil and Telugu);"
        " refs/pr/3",
        (
            ModelFile("README.md", 2364, git_oid="828325e8652078a5b186784252eab1b10c69356f"),
            ModelFile("config.json", 1395, git_oid="2af7a8ac7c3897063be92dda1e363ffc768a407a"),
            ModelFile(
                "generation_config.json", 293, git_oid="325a15ec6bd3494e255b70e4c88a522df594d507"
            ),
            ModelFile(
                "model.safetensors",
                307839452,
                sha256="9b692f5c6ac784497553485a7a572ad9618cc2256408e78cd60037fa6d949955",
            ),
            ModelFile("source.spm", 1174230, git_oid="4d56749e95f5791b696d5b6eab1d0a6a09785b70"),
            ModelFile("target.spm", 818197, git_oid="94027e7950a6a14a593abe8b2f398862ab706bda"),
            ModelFile(
                "tokenizer_config.json", 44, git_oid="4adb75fe4546255a9eaf7803bf882359826a492f"
            ),
            ModelFile("vocab.json", 2344546, git_oid="42869da793c3d8e5d340d44ccc6c25a897934e25"),
        ),
    ),
    # Evaluated in spike S-17b at the owner's request (2026-12-11): direct translation
    # between any two of its 200 languages, LoRA and QLoRA. Not served until the owner
    # decides after S-17b; ADR-0028's directions use MarianMT. Pinned under ADR-0009
    # Addendum A: main holds only pickle.
    PretrainedModel(
        name="nllb-200-distilled-600m",
        repo_id="facebook/nllb-200-distilled-600M",
        revision="a3e77be725cf30383f1faeb8d2f0b0ea98ac554e",
        role="translator",
        display="NLLB-200 distilled 600M",
        licence="CC-BY-NC-4.0",
        purpose=(
            "Translate's *Better* engine, a short GPU job: all six directions among English,"
            " Hindi and Kannada (TRANS-1.1, ADR-0028 Addendum A); non-commercial licence;"
            " refs/pr/45"
        ),
        files=(
            ModelFile("README.md", 7667, git_oid="489890f6973db2448e698120b132fc8e2fcfb304"),
            ModelFile("config.json", 846, git_oid="91ba54326eccfdb17a06a7d110df3d71f39b84b8"),
            ModelFile(
                "generation_config.json", 189, git_oid="4c6d168201607a22255bee55a6ed092b0e3ed7a1"
            ),
            ModelFile(
                "model.safetensors",
                2460355912,
                sha256="5e1b5a7011b5663bc5144ea66807a07cc56cc818cb7ac57ff1dd44fb4e2e2667",
            ),
            ModelFile(
                "sentencepiece.bpe.model",
                4852054,
                sha256="14bb8dfb35c0ffdea7bc01e56cea38b9e3d5efcdcb9c251d6b40538e1aab555a",
            ),
            ModelFile(
                "special_tokens_map.json", 3548, git_oid="02fba84e401dd2017999a39cac2c1278591c3a03"
            ),
            ModelFile(
                "tokenizer.json",
                17331176,
                sha256="e316b82de11d0f951f370943b3c438311629547285129b0b81dadabd01bca665",
            ),
            ModelFile(
                "tokenizer_config.json", 564, git_oid="742aa330eae62f661fe28ff3fdd1d216d1481294"
            ),
        ),
    ),
)


def _external_registry_path(models_dir: Path) -> Path:
    return models_dir / EXTERNAL_REGISTRY_FILE


def _model_from_dict(data: Mapping[str, Any]) -> PretrainedModel:
    raw_files = cast(list[dict[str, Any]], data.get("files") or [])
    files = tuple(
        ModelFile(
            path=str(f["path"]),
            size=int(f["size"]),
            sha256=str(f["sha256"]) if f.get("sha256") is not None else None,
            git_oid=str(f["git_oid"]) if f.get("git_oid") is not None else None,
        )
        for f in raw_files
    )
    return PretrainedModel(
        name=str(data["name"]),
        repo_id=str(data["repo_id"]),
        revision=str(data["revision"]),
        role=cast(Role, str(data["role"])),
        display=str(data["display"]),
        licence=str(data["licence"]),
        purpose=str(data["purpose"]),
        files=files,
        source_kind=str(data.get("source_kind") or "huggingface"),
        family=str(data.get("family") or ""),
    )


def _model_to_dict(
    model: PretrainedModel, *, config_summary: Mapping[str, Any] | None = None
) -> dict[str, Any]:
    return {
        "name": model.name,
        "repo_id": model.repo_id,
        "revision": model.revision,
        "role": model.role,
        "display": model.display,
        "licence": model.licence,
        "purpose": model.purpose,
        "source_kind": model.source_kind,
        "family": model.family,
        "files": [
            {"path": f.path, "size": f.size, "sha256": f.sha256, "git_oid": f.git_oid}
            for f in model.files
        ],
        "config_summary": dict(config_summary or {}),
    }


def _read_external_entries(models_dir: Path) -> list[dict[str, Any]]:
    path = _external_registry_path(models_dir)
    if not path.is_file():
        return []
    try:
        raw: Any = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(raw, dict):
            entries = cast(dict[str, Any], raw).get("models")
            if isinstance(entries, list):
                return [
                    dict(cast(dict[str, Any], e))
                    for e in cast(list[Any], entries)
                    if isinstance(e, dict)
                ]
    except (OSError, ValueError, TypeError):
        return []
    return []


def load_external_models(models_dir: Path) -> dict[str, PretrainedModel]:
    """Read approved external models from ``models_dir/external-registry.json``."""
    found: dict[str, PretrainedModel] = {}
    for entry in _read_external_entries(models_dir):
        try:
            model = _model_from_dict(entry)
        except (KeyError, ValueError, TypeError):
            continue
        if model.name not in CATALOG:
            found[model.name] = model
    return found


def external_config_summary(models_dir: Path, name: str) -> dict[str, Any]:
    """Return the stored ``config_summary`` for an external model, or empty dict."""
    for entry in _read_external_entries(models_dir):
        if str(entry.get("name")) == name and isinstance(entry.get("config_summary"), dict):
            return dict(cast(dict[str, Any], entry["config_summary"]))
    return {}


def save_external_registry(
    models_dir: Path,
    entries: Sequence[tuple[PretrainedModel, Mapping[str, Any]]],
) -> None:
    """Atomically write ``models_dir/external-registry.json`` (ADR-0034 §2)."""
    models_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "version": 1,
        "models": [_model_to_dict(m, config_summary=cfg) for m, cfg in entries],
    }
    target = _external_registry_path(models_dir)
    partial = target.with_name(target.name + ".part")
    partial.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    os.replace(partial, target)


def all_models(models_dir: Path | None = None) -> dict[str, PretrainedModel]:
    """Built-in allow-list merged with owner-approved external models (REG-1.6)."""
    if models_dir is None:
        return dict(CATALOG)
    return {**CATALOG, **load_external_models(models_dir)}


def get_model(name: str, *, models_dir: Path | None = None) -> PretrainedModel:
    """The allowed model called ``name``; anything else is refused (NFR-8)."""
    available = all_models(models_dir)
    model = available.get(name)
    if model is None:
        raise ModelNotAllowed(
            f"{name!r} is not on the model allow-list.",
            suggested_action=f"Use one of: {', '.join(sorted(available))}, or add it via "
            "SCR-11 Add external model / `python -m stratal.cli models propose`.",
        )
    return model


def model_dir(models_dir: Path, model: PretrainedModel) -> Path:
    """Where a model's files live: one folder per name and revision."""
    return models_dir / model.name / model.revision


def local_path(models_dir: Path, name: str) -> Path:
    """The folder of a pulled/imported, verified model. Never downloads (NFR-7)."""
    model = get_model(name, models_dir=models_dir)
    folder = model_dir(models_dir, model)
    if not (folder / STAMP).is_file():
        raise ModelNotPulled(
            f"Model {name!r} has not been pulled.",
            suggested_action=f"Run: python -m stratal.cli models pull {name}",
        )
    return folder
