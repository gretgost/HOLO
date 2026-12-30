"""Configuration for HOLO (100% from-scratch, zero external AI, zero API)."""

from __future__ import annotations

import os
from dataclasses import dataclass, replace
from pathlib import Path


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on", "হ্যাঁ"}


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def _env_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        return float(raw)
    except ValueError:
        return default


BRAIN_PRESETS: dict[str, dict[str, int]] = {
    "tiny": {"d_model": 128, "n_heads": 4, "n_layers": 4, "block_size": 192},
    # block_size is in UTF-8 bytes. Bengali text takes ~3 bytes/char, so 384+ bytes
    # lets the brain learn a complete natural answer instead of cutting it mid-word.
    # small = CPU-safe fallback; large/xl/xxl = T4/L4/A100 GPU presets (0 pretrained weights).
    "small": {"d_model": 192, "n_heads": 6, "n_layers": 6, "block_size": 384},
    "medium": {"d_model": 256, "n_heads": 8, "n_layers": 6, "block_size": 448},
    "large": {"d_model": 384, "n_heads": 6, "n_layers": 8, "block_size": 576},
    "xl": {"d_model": 512, "n_heads": 8, "n_layers": 10, "block_size": 576},
    "xxl": {"d_model": 640, "n_heads": 10, "n_layers": 12, "block_size": 576},
}
BRAIN_PRESET_ORDER: list[str] = ["tiny", "small", "medium", "large", "xl", "xxl"]
# "auto" picks the biggest preset that fits the GPU VRAM (see resolve_brain_size).
AUTO_BRAIN_VRAM_TIERS: list[tuple[float, str]] = [
    (40.0, "xxl"),  # A100 40GB+
    (20.0, "xl"),   # L4 24GB / A10G
    (13.0, "xl"),   # T4 16GB (15.8 GiB usable) -> default "auto" target
    (7.0, "large"), # small GPU (8GB)
]
AUTO_BRAIN_CPU_PRESET = "small"


def brain_param_count(cfg: dict[str, int]) -> int:
    """Exact parameter count for a MiniGPT preset (tied embeddings, SwiGLU MLP, RMSNorm)."""
    d = int(cfg["d_model"])
    layers = int(cfg["n_layers"])
    block = int(cfg["block_size"])
    hidden = max(64, (int(d * 8 / 3) + 31) // 32 * 32)
    # vocab is 260 (4 special ids + 256 bytes); head is tied to tok_emb
    per_layer = 4 * d * d + 3 * d * hidden + 2 * d  # qkv+proj, w1/w2/w3, 2 RMSNorm weights
    return int(layers * per_layer + d + 260 * d + block * d)  # + final RMSNorm + tok_emb + pos_emb


def preset_name_for_cfg(cfg: dict[str, int] | None) -> str:
    if not isinstance(cfg, dict):
        return "unknown"
    for name, preset in BRAIN_PRESETS.items():
        if all(int(cfg.get(k, -1)) == int(v) for k, v in preset.items()):
            return name
    return f"custom({cfg.get('d_model')}d/{cfg.get('n_layers')}L/{cfg.get('block_size')}b)"


def preset_rank(cfg: dict[str, int] | None) -> int:
    """Bigger = more parameters; used to decide one-way brain upgrades."""
    try:
        return brain_param_count(cfg or {})
    except Exception:
        return 0


def gpu_info(torch_module=None) -> dict[str, object]:
    """Return CUDA name + VRAM without importing torch unless needed."""
    info: dict[str, object] = {"cuda": False, "name": "", "vram_gb": 0.0, "capability": ""}
    try:
        if torch_module is None:
            import torch as torch_module  # type: ignore
        if torch_module is not None and torch_module.cuda.is_available():
            props = torch_module.cuda.get_device_properties(0)
            info["cuda"] = True
            info["name"] = str(getattr(props, "name", "CUDA GPU")).strip() or "CUDA GPU"
            info["vram_gb"] = round(float(props.total_memory) / (1024 ** 3), 1)
            info["capability"] = f"sm_{getattr(props, 'major', 0)}{getattr(props, 'minor', 0)}"
    except Exception:
        pass
    return info


def resolve_brain_size(settings: "Settings", torch_module=None, vram_gb: float | None = None) -> str:
    """Resolve the brain preset. ``auto`` = biggest preset that fits available VRAM."""
    size = str(getattr(settings, "brain_size", "auto") or "auto").strip().lower()
    if size in BRAIN_PRESETS:
        return size
    if vram_gb is None:
        info = gpu_info(torch_module)
        vram_gb = float(info.get("vram_gb") or 0.0) if info.get("cuda") else 0.0
    for min_gb, preset in AUTO_BRAIN_VRAM_TIERS:
        if vram_gb >= min_gb:
            return preset
    return AUTO_BRAIN_CPU_PRESET


@dataclass
class Settings:
    # Identity Lock (from HOLO PDF Training Manual)
    assistant_name: str = "HOLO"
    creator_name: str = "arafat54010"
    timezone_offset_hours: int = 6  # Asia/Dhaka (UTC+6)

    # From-scratch PyTorch Brain (saved in Google Drive cloud storage)
    # "auto" = biggest preset that fits the GPU (T4 -> xl, CPU -> small).
    # Fixed name also works: tiny | small | medium | large | xl | xxl
    brain_size: str = "auto"
    brain_filename: str = "holo_brain.pt"
    # Full learned answers are up to ~550 UTF-8 bytes (Bengali = 3 bytes/char);
    # 320 tokens with the KV-cache decoder is fast and stops early at EOS.
    brain_max_new_tokens: int = 320
    brain_temperature: float = 0.65
    brain_top_k: int = 16
    brain_min_steps_for_reply: int = 20
    brain_max_loss_for_reply: float = 3.0
    # The brain only speaks directly when the user's question is close to a
    # question it was actually trained on. Unknown questions go to verified
    # memory / tools / live research instead of guessing.
    brain_confidence_min: float = 0.62

    # Cloud Storage (Body + Information on Google Drive)
    drive_folder: str = "MyAI"
    data_dir: str = ""

    # Research & Behaviour (always fast background lookup when not in memory)
    research_mode: str = "auto"  # auto | always | never
    auto_research_fallback: bool = True
    memory_top_k: int = 5
    memory_min_score: float = 0.10
    # Q&A answers are returned only when the whole question is a close match
    qa_min_score: float = 0.68
    # Document / research snippets need a real keyword overlap + score
    doc_min_score: float = 0.34
    teach_new_word_chance: float = 0.25
    auto_save_research_training: bool = True

    # Web Research limits (fast: fewer pages, shorter timeout, still verified sources)
    search_max_results: int = 4
    fetch_max_sources: int = 2
    fetch_max_chars: int = 6000
    request_timeout: int = 5

    # UI
    share_ui: bool = True

    @classmethod
    def from_env(cls) -> "Settings":
        s = cls()
        s.assistant_name = os.getenv("MYAI_NAME", s.assistant_name).strip() or s.assistant_name
        s.creator_name = os.getenv("MYAI_CREATOR", s.creator_name).strip() or s.creator_name
        s.timezone_offset_hours = _env_int("MYAI_TZ_OFFSET", s.timezone_offset_hours)
        size = os.getenv("MYAI_BRAIN_SIZE", s.brain_size).strip().lower()
        s.brain_size = size if (size == "auto" or size in BRAIN_PRESETS) else "auto"
        s.brain_filename = os.getenv("MYAI_BRAIN_FILE", s.brain_filename).strip() or "holo_brain.pt"
        s.brain_max_new_tokens = _env_int("MYAI_MAX_NEW_TOKENS", s.brain_max_new_tokens)
        s.brain_temperature = _env_float("MYAI_TEMPERATURE", s.brain_temperature)
        s.brain_top_k = _env_int("MYAI_TOP_K", s.brain_top_k)
        s.brain_min_steps_for_reply = _env_int("MYAI_BRAIN_MIN_STEPS", s.brain_min_steps_for_reply)
        s.brain_max_loss_for_reply = _env_float("MYAI_BRAIN_MAX_LOSS", s.brain_max_loss_for_reply)
        s.brain_confidence_min = _env_float("MYAI_BRAIN_CONFIDENCE", s.brain_confidence_min)
        s.drive_folder = os.getenv("MYAI_DRIVE_FOLDER", s.drive_folder).strip() or "MyAI"
        s.data_dir = os.getenv("MYAI_DATA_DIR", s.data_dir).strip()
        mode = os.getenv("MYAI_RESEARCH_MODE", s.research_mode).strip().lower()
        s.research_mode = mode if mode in {"auto", "always", "never"} else "auto"
        s.auto_research_fallback = _env_bool("MYAI_AUTO_RESEARCH_FALLBACK", s.auto_research_fallback)
        s.memory_top_k = _env_int("MYAI_MEMORY_TOP_K", s.memory_top_k)
        s.memory_min_score = _env_float("MYAI_MEMORY_MIN_SCORE", s.memory_min_score)
        s.qa_min_score = _env_float("MYAI_QA_MIN_SCORE", s.qa_min_score)
        s.doc_min_score = _env_float("MYAI_DOC_MIN_SCORE", s.doc_min_score)
        s.teach_new_word_chance = _env_float("MYAI_NEW_WORD_CHANCE", s.teach_new_word_chance)
        s.auto_save_research_training = _env_bool("MYAI_AUTO_SAVE_RESEARCH", s.auto_save_research_training)
        s.search_max_results = _env_int("MYAI_SEARCH_MAX_RESULTS", s.search_max_results)
        s.fetch_max_sources = _env_int("MYAI_FETCH_MAX_SOURCES", s.fetch_max_sources)
        s.fetch_max_chars = _env_int("MYAI_FETCH_MAX_CHARS", s.fetch_max_chars)
        s.request_timeout = _env_int("MYAI_REQUEST_TIMEOUT", s.request_timeout)
        s.share_ui = _env_bool("MYAI_SHARE", s.share_ui)
        return s

    def with_data_dir(self, path: str | Path) -> "Settings":
        return replace(self, data_dir=str(path))


def auto_train_batch_size(vram_gb: float, is_cuda: bool, seq_count: int | None = None) -> int:
    """Batch size that keeps T4/L4/A100 Tensor Cores busy (OOM still halves safely)."""
    if not is_cuda:
        return 8
    if vram_gb >= 40:
        base = 96
    elif vram_gb >= 20:
        base = 80
    elif vram_gb >= 13:
        base = 64
    elif vram_gb >= 7:
        base = 32
    else:
        base = 16
    if seq_count:
        base = max(1, min(base, int(seq_count)))
    return base


def resolve_data_dir(settings: Settings | None = None) -> Path:
    """Cloud-first data directory: Google Drive on Colab, local folder otherwise."""
    settings = settings or Settings.from_env()
    if settings.data_dir:
        return Path(settings.data_dir).expanduser()
    drive_root = Path("/content/drive/MyDrive")
    if drive_root.exists():
        return drive_root / settings.drive_folder
    return Path.cwd() / "myai_data"


def resolve_brain_path(settings: Settings | None = None) -> Path:
    """Brain lives inside the cloud data folder (MyDrive/MyAI/body/), never on a PC."""
    settings = settings or Settings.from_env()
    custom = os.getenv("MYAI_BRAIN_PATH", "").strip()
    if custom:
        target = Path(custom).expanduser()
        target.parent.mkdir(parents=True, exist_ok=True)
        return target
    base = resolve_data_dir(settings) / "body"
    base.mkdir(parents=True, exist_ok=True)
    return base / settings.brain_filename
