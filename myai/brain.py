"""100% From-Scratch PyTorch Mini-GPT Brain for HOLO (zero pretrained weights, zero API)."""

from __future__ import annotations

import math
import os
import random
import shutil
import tempfile
import threading
import time
from collections import deque
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Callable

from .config import (
    BRAIN_PRESETS,
    Settings,
    auto_train_batch_size,
    brain_param_count,
    gpu_info,
    preset_name_for_cfg,
    preset_rank,
    resolve_brain_size,
)
from .holo_seed import SEED_DIALOGUES
from .skills_seed import SKILL_DIALOGUES
from .storage import Storage, utc_now
from .tokenizer import BOS_ID, EOS_ID, PAD_ID, VOCAB_SIZE, ByteTokenizer


class MyAIBrain:
    def __init__(self, settings: Settings, brain_path: Path, backup_path: Path | None = None):
        self.settings = settings
        self.brain_path = Path(brain_path)
        self.backup_path = Path(backup_path) if backup_path else None
        self.tokenizer = ByteTokenizer()
        self.model: Any = None
        self._torch: Any = None
        self.device: str = "cpu"
        self._gpu: dict[str, Any] = {}
        self._torch_error: str | None = None
        self._io_lock = threading.RLock()
        self._training = False
        self.meta: dict[str, Any] = {
            "version": "3.1.0",
            "ai_name": settings.assistant_name,
            "creator": settings.creator_name,
            "brain_size": settings.brain_size,
            "steps": 0,
            "epochs": 0,
            "last_loss": None,
            "examples_seen": 0,
            "created_at": None,
            "updated_at": None,
            "from_scratch": True,
            "external_ai": "NONE",
        }
        self._loaded = False

    # ------------------------------------------------------------ model builder
    def _build_nn(self, torch: Any, cfg: dict[str, int]) -> Any:
        nn = torch.nn
        F = torch.nn.functional
        has_sdpa = hasattr(F, "scaled_dot_product_attention")

        class RMSNorm(nn.Module):
            def __init__(self, dim: int, eps: float = 1e-6):
                super().__init__()
                self.eps = eps
                self.weight = nn.Parameter(torch.ones(dim))

            def forward(self, x: Any) -> Any:
                norm = x.float().pow(2).mean(-1, keepdim=True).add(self.eps).rsqrt()
                return (x.float() * norm).type_as(x) * self.weight

        class CausalSelfAttention(nn.Module):
            def __init__(self, d_model: int, n_heads: int, block_size: int, dropout: float = 0.1):
                super().__init__()
                self.n_heads = n_heads
                self.head_dim = d_model // n_heads
                self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
                self.proj = nn.Linear(d_model, d_model, bias=False)
                self.drop = nn.Dropout(dropout)
                self.dropout = dropout
                self.has_sdpa = has_sdpa
                if not has_sdpa:
                    # Fallback path for old PyTorch without fused attention
                    mask = torch.tril(torch.ones(block_size, block_size)).view(1, 1, block_size, block_size)
                    self.register_buffer("mask", mask, persistent=False)

            def forward(self, x: Any, kv: Any = None) -> tuple[Any, Any]:
                B, T, C = x.shape
                q, k, v = self.qkv(x).split(C, dim=2)
                q = q.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
                k = k.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
                v = v.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
                past_len = 0
                new_kv = None
                if kv is not None:
                    prev_k, prev_v = kv
                    if prev_k is not None:
                        past_len = int(prev_k.shape[2])
                        k = torch.cat([prev_k, k], dim=2)
                        v = torch.cat([prev_v, v], dim=2)
                    new_kv = (k, v)
                if self.has_sdpa:
                    # Fused memory-efficient attention on T4 Tensor Cores: no B*H*T*T matrix in VRAM.
                    p = self.dropout if self.training else 0.0
                    if T > 1 and past_len > 0:
                        bool_mask = torch.ones(T, past_len + T, dtype=torch.bool, device=x.device).tril(diagonal=past_len)
                        y = F.scaled_dot_product_attention(q, k, v, attn_mask=bool_mask, dropout_p=p, is_causal=False)
                    else:
                        y = F.scaled_dot_product_attention(q, k, v, dropout_p=p, is_causal=bool(T > 1))
                else:
                    att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(self.head_dim))
                    if T > 1:
                        if past_len == 0:
                            att = att.masked_fill(self.mask[:, :, :T, :T] == 0, float("-inf"))
                        else:
                            bool_mask = torch.ones(T, past_len + T, dtype=torch.bool, device=x.device).tril(diagonal=past_len)
                            att = att.masked_fill(~bool_mask, float("-inf"))
                    y = self.drop(F.softmax(att, dim=-1)) @ v
                y = y.transpose(1, 2).contiguous().view(B, T, C)
                return self.drop(self.proj(y)), new_kv

        class SwiGLU(nn.Module):
            def __init__(self, d_model: int, dropout: float = 0.1):
                super().__init__()
                hidden = max(64, (int(d_model * 8 / 3) + 31) // 32 * 32)
                self.w1 = nn.Linear(d_model, hidden, bias=False)
                self.w2 = nn.Linear(hidden, d_model, bias=False)
                self.w3 = nn.Linear(d_model, hidden, bias=False)
                self.drop = nn.Dropout(dropout)

            def forward(self, x: Any) -> Any:
                return self.drop(self.w2(F.silu(self.w1(x)) * self.w3(x)))

        class Block(nn.Module):
            def __init__(self, d_model: int, n_heads: int, block_size: int):
                super().__init__()
                self.n1 = RMSNorm(d_model)
                self.attn = CausalSelfAttention(d_model, n_heads, block_size)
                self.n2 = RMSNorm(d_model)
                self.mlp = SwiGLU(d_model)

            def forward(self, x: Any, kv: Any = None) -> tuple[Any, Any]:
                a, new_kv = self.attn(self.n1(x), kv)
                x = x + a
                return x + self.mlp(self.n2(x)), new_kv

        class MiniGPT(nn.Module):
            def __init__(self, vocab_size: int, d_model: int, n_heads: int, n_layers: int, block_size: int):
                super().__init__()
                self.block_size = block_size
                self.tok_emb = nn.Embedding(vocab_size, d_model, padding_idx=PAD_ID)
                self.pos_emb = nn.Embedding(block_size, d_model)
                self.blocks = nn.ModuleList([Block(d_model, n_heads, block_size) for _ in range(n_layers)])
                self.ln_f = RMSNorm(d_model)
                self.head = nn.Linear(d_model, vocab_size, bias=False)
                self.head.weight = self.tok_emb.weight
                # GPT-style scaled init: initial loss ≈ ln(260) instead of huge random
                # logits (std ~ sqrt(d)), so big brains train stably from step 1.
                for mod in self.modules():
                    if isinstance(mod, nn.Linear):
                        nn.init.normal_(mod.weight, mean=0.0, std=0.02)
                    elif isinstance(mod, nn.Embedding):
                        nn.init.normal_(mod.weight, mean=0.0, std=0.02)
                residual_std = 0.02 / math.sqrt(2 * n_layers)
                for blk in self.blocks:
                    nn.init.normal_(blk.attn.proj.weight, mean=0.0, std=residual_std)
                    nn.init.normal_(blk.mlp.w2.weight, mean=0.0, std=residual_std)

            def forward_cached(self, idx: Any, past_kv: Any = None) -> tuple[Any, Any]:
                _, T = idx.shape
                past_len = 0
                if past_kv is not None and len(past_kv) > 0 and past_kv[0] is not None and past_kv[0][0] is not None:
                    past_len = int(past_kv[0][0].shape[2])
                pos = torch.arange(past_len, past_len + T, dtype=torch.long, device=idx.device)
                x = self.tok_emb(idx) + self.pos_emb(pos)
                new_kv = [] if past_kv is not None else None
                for i, block in enumerate(self.blocks):
                    if past_kv is None:
                        layer_kv = None
                    elif i < len(past_kv):
                        layer_kv = past_kv[i]
                    else:
                        # prefill: cache requested but empty -> (None, None) starts a fresh KV list
                        layer_kv = (None, None)
                    x, kv = block(x, layer_kv)
                    if new_kv is not None:
                        new_kv.append(kv)
                logits = self.head(self.ln_f(x))
                return logits, new_kv

            def forward(self, idx: Any, targets: Any = None) -> tuple[Any, Any]:
                logits, _ = self.forward_cached(idx, None)
                loss = None
                if targets is not None:
                    loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1), ignore_index=PAD_ID)
                return logits, loss

        return MiniGPT(VOCAB_SIZE, cfg["d_model"], cfg["n_heads"], cfg["n_layers"], cfg["block_size"])

    # ------------------------------------------------------------ load / migrate
    def _archive_checkpoint(self, candidate: Path, saved_cfg: dict[str, Any]) -> Path:
        """Move an old checkpoint into brain_backup/archive (never delete learned work)."""
        try:
            backup_root = self.backup_path.parent if self.backup_path else (self.brain_path.parent / "brain_backup")
            archive_dir = backup_root / "archive"
            archive_dir.mkdir(parents=True, exist_ok=True)
            stamp = time.strftime("%Y%m%d-%H%M%S")
            old_name = preset_name_for_cfg(saved_cfg).replace("(", "").replace(")", "").replace("/", "-")
            which = "main" if candidate == self.brain_path else "backup"
            # keep the brain filename recognizable (holo_brain_<preset>_<stamp>_<which>.pt)
            stem = self.brain_path.stem
            target = archive_dir / f"{stem}_{old_name}_{stamp}_{which}.pt"
            n = 2
            while target.exists():
                target = archive_dir / f"{stem}_{old_name}_{stamp}_{which}_{n}.pt"
                n += 1
            shutil.move(str(candidate), str(target))
            return target
        except Exception as exc:
            print(f"[HOLO Brain] Archive warning ({type(exc).__name__}: {exc})", flush=True)
            return candidate

    def ensure_loaded(self) -> None:
        with self._io_lock:
            self._ensure_loaded_locked()

    def _ensure_loaded_locked(self) -> None:
        if self._loaded:
            return
        try:
            import torch
        except Exception as exc:
            self._torch = None
            self.model = None
            self.device = "unavailable"
            self._torch_error = f"{type(exc).__name__}: {exc}"
            return

        self._torch = torch
        self._torch_error = None
        self._gpu = gpu_info(torch)
        self.device = "cuda" if self._gpu.get("cuda") else "cpu"
        # Faster math on T4 GPU (Tensor Cores); safe no-op on CPU.
        try:
            if hasattr(torch, "set_float32_matmul_precision"):
                torch.set_float32_matmul_precision("high")
            if self.device == "cuda":
                torch.backends.cuda.matmul.allow_tf32 = True
                torch.backends.cudnn.allow_tf32 = True
                torch.backends.cudnn.benchmark = True
                if hasattr(torch.backends.cuda, "enable_flash_sdp"):
                    torch.backends.cuda.enable_flash_sdp(True)
                if hasattr(torch.backends.cuda, "enable_mem_efficient_sdp"):
                    torch.backends.cuda.enable_mem_efficient_sdp(True)
        except Exception:
            pass

        vram_gb = float(self._gpu.get("vram_gb") or 0.0)
        wanted_name = resolve_brain_size(self.settings, torch, vram_gb=vram_gb)
        wanted_cfg = dict(BRAIN_PRESETS[wanted_name])
        auto_mode = str(self.settings.brain_size).strip().lower() == "auto"

        candidates: list[Path] = [self.brain_path]
        if self.backup_path and self.backup_path != self.brain_path:
            candidates.append(self.backup_path)
        for candidate in candidates:
            if not candidate.exists():
                continue
            try:
                # Load on CPU first so a busy GPU never breaks app startup.
                ckpt = torch.load(str(candidate), map_location="cpu", weights_only=False)
                saved_cfg = ckpt.get("config") or wanted_cfg
                # One-way upgrade: an old small brain opened on a real GPU becomes the
                # biggest preset that fits. The old checkpoint is archived (never deleted)
                # and every taught Q&A / skill / chat pair in Drive is retrained into it.
                if (
                    auto_mode
                    and self.device == "cuda"
                    and preset_rank(saved_cfg) > 0
                    and preset_rank(saved_cfg) < preset_rank(wanted_cfg)
                ):
                    archived = self._archive_checkpoint(candidate, saved_cfg)
                    print(
                        f"[HOLO Brain] Auto-upgrade: {preset_name_for_cfg(saved_cfg)} → {wanted_name} "
                        f"({brain_param_count(wanted_cfg):,} params). Old brain archive: {archived}. "
                        "আপনার শেখানো সব Q&A/মেমোরি ডেটা Drive-তে আছে → নতুন বড় Brain-এ সব আবার শেখানো হবে।",
                        flush=True,
                    )
                    continue
                model = self._build_nn(torch, saved_cfg)
                model.load_state_dict(ckpt["state_dict"])
                try:
                    model.to(self.device)
                except Exception:
                    self.device = "cpu"
                    model.to(self.device)
                model.eval()
                self.model = model
                self.meta = dict(self.meta, **(ckpt.get("meta") or {}))
                self.meta["config"] = saved_cfg
                self.meta["brain_size"] = preset_name_for_cfg(saved_cfg)
                self.meta.pop("torch_error", None)
                self._loaded = True
                if candidate != self.brain_path:
                    try:
                        shutil.copy2(candidate, self.brain_path)
                        print(f"[HOLO Brain] Restored brain from backup: {candidate}")
                    except Exception:
                        pass
                return
            except Exception as exc:
                print(f"[HOLO Brain] Could not load checkpoint {candidate} ({type(exc).__name__}: {exc}); trying next.")

        # Fresh from-scratch brain (no pretrained weights anywhere)
        try:
            self.model = self._build_nn(torch, wanted_cfg)
            try:
                self.model.to(self.device)
            except Exception:
                self.device = "cpu"
                self.model.to(self.device)
            self.model.eval()
        except Exception as exc:
            self._torch_error = f"model init failed: {type(exc).__name__}: {exc}"
            self.model = None
            self.device = "unavailable"
            return
        now = utc_now()
        self.meta.update(
            {
                "config": wanted_cfg,
                "brain_size": wanted_name,
                "created_at": now,
                "updated_at": now,
            }
        )
        self._loaded = True
        print(
            f"[HOLO Brain] New from-scratch brain ready: preset={wanted_name} | "
            f"params={brain_param_count(wanted_cfg):,} | device={self.device}"
            + (f" ({self._gpu.get('name')} {vram_gb:.1f}GB)" if self.device == "cuda" else ""),
            flush=True,
        )

    # ------------------------------------------------------------ save / backup
    def save(self, path: Path | None = None) -> Path:
        self.ensure_loaded()
        if self.model is None or self._torch is None:
            raise RuntimeError(self._torch_error or "PyTorch model is not available.")
        target = Path(path or self.brain_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        self.meta["updated_at"] = utc_now()
        cfg = self.meta.get("config") or BRAIN_PRESETS[self.settings.brain_size]
        payload = {
            "config": cfg,
            "state_dict": {k: v.detach().cpu() for k, v in self.model.state_dict().items()},
            "meta": dict(self.meta),
        }
        # Atomic write: a disconnect mid-save can never corrupt the cloud checkpoint.
        fd, tmp_name = tempfile.mkstemp(prefix=".brain-", suffix=".pt", dir=str(target.parent))
        os.close(fd)
        try:
            self._torch.save(payload, tmp_name)
            os.replace(tmp_name, target)
        finally:
            if os.path.exists(tmp_name):
                try:
                    os.remove(tmp_name)
                except OSError:
                    pass
        return target

    def backup_to_cloud(self, storage: Storage) -> None:
        """Keep a safety copy of the brain in Cloud so a recycled runtime never loses training."""
        try:
            if not self.brain_path.exists():
                return
            dst = storage.root / "brain_backup" / self.brain_path.name
            if dst.resolve() == self.brain_path.resolve():
                return
            dst.parent.mkdir(parents=True, exist_ok=True)
            tmp = dst.with_name(dst.name + ".tmp")
            shutil.copyfile(self.brain_path, tmp)
            os.replace(tmp, dst)
        except Exception:
            pass

    def _fast_autosave_path(self) -> Path | None:
        """On Colab keep the 10s autosave on fast local SSD, then sync Drive every ~45s.
        That keeps the GPU at full speed even with a 100MB+ big brain checkpoint."""
        try:
            bp = self.brain_path.resolve()
            if str(bp).startswith("/content/drive") and Path("/content").exists():
                fast_dir = Path("/content/.holo_autosave")
                fast_dir.mkdir(parents=True, exist_ok=True)
                return fast_dir / bp.name
        except Exception:
            pass
        return None

    def load_from_file(self, src_path: str | Path) -> dict[str, Any]:
        src = Path(src_path)
        if not src.exists():
            raise FileNotFoundError(f"Brain file not found: {src}")
        self.brain_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, self.brain_path)
        self._loaded = False
        self.model = None
        self.ensure_loaded()
        return self.status()

    def param_count(self) -> int:
        self.ensure_loaded()
        if self.model is None:
            return 0
        return int(sum(p.numel() for p in self.model.parameters()))

    def file_size_mb(self) -> float:
        return round(self.brain_path.stat().st_size / (1024 * 1024), 2) if self.brain_path.exists() else 0.0

    def is_ready_for_reply(self) -> bool:
        self.ensure_loaded()
        loss = self.meta.get("last_loss")
        ready = int(self.meta.get("steps") or 0) >= self.settings.brain_min_steps_for_reply and loss is not None and float(loss) <= self.settings.brain_max_loss_for_reply
        return bool(ready and self.model is not None)

    def status(self) -> dict[str, Any]:
        self.ensure_loaded()
        device = self.device
        if self.model is None:
            device = f"unavailable ({self._torch_error or 'torch missing'})"
        cfg = self.meta.get("config") or {}
        gpu = self._gpu or {}
        vram = float(gpu.get("vram_gb") or 0.0)
        return {
            "brain_path": str(self.brain_path),
            "backup_path": str(self.backup_path) if self.backup_path else "",
            "size_mb": self.file_size_mb(),
            "params": self.param_count(),
            "device": device,
            "gpu_name": str(gpu.get("name") or ""),
            "vram_gb": vram,
            "preset": preset_name_for_cfg(cfg) if cfg else str(self.settings.brain_size),
            "block_size": int(cfg.get("block_size") or 0),
            "auto_batch": auto_train_batch_size(vram, device == "cuda"),
            "steps": int(self.meta.get("steps") or 0),
            "epochs": int(self.meta.get("epochs") or 0),
            "last_loss": self.meta.get("last_loss"),
            "ready_to_generate": self.is_ready_for_reply(),
            "external_ai": "NONE (100% HOLO by arafat54010)",
        }

    # ------------------------------------------------------------ generation
    @staticmethod
    def _sample_token(torch: Any, logits: Any, temp: float, top_k: int) -> int:
        logits = logits / temp
        if top_k < logits.size(-1):
            vals, _ = torch.topk(logits, top_k)
            logits[logits < vals[:, [-1]]] = float("-inf")
        return int(torch.multinomial(torch.nn.functional.softmax(logits, dim=-1), num_samples=1).item())

    def generate(self, user_text: str, max_new_tokens: int | None = None) -> str:
        self.ensure_loaded()
        torch = self._torch
        if self.model is None or torch is None:
            return ""
        # Never run generation on the same model while a training loop is
        # updating it (chat then falls back to memory/research instead of blocking).
        if self._training:
            return ""
        cfg = self.meta.get("config") or BRAIN_PRESETS[self.settings.brain_size]
        block_size = int(cfg["block_size"])
        max_new = max(16, int(max_new_tokens or self.settings.brain_max_new_tokens))
        temp = max(0.1, float(self.settings.brain_temperature))
        top_k = max(1, int(self.settings.brain_top_k))
        ids = ([BOS_ID] + self.tokenizer.encode(f"U: {(user_text or '').strip()}\nH: "))[-(block_size - 16):]
        max_new = max(1, min(max_new, block_size - len(ids)))
        self.model.eval()
        gen: list[int] = []
        try:
            with torch.no_grad():
                x = torch.tensor([ids], dtype=torch.long, device=self.device)
                # KV-cache decode: one token per forward pass instead of re-reading the whole prompt.
                logits, past = self.model.forward_cached(x, [])
                next_id = self._sample_token(torch, logits[:, -1, :], temp, top_k)
                for _ in range(max_new):
                    if next_id == EOS_ID:
                        break
                    gen.append(next_id)
                    if len(gen) >= max_new:
                        break
                    step = torch.tensor([[next_id]], dtype=torch.long, device=self.device)
                    logits, past = self.model.forward_cached(step, past)
                    next_id = self._sample_token(torch, logits[:, -1, :], temp, top_k)
        finally:
            try:
                self.model.eval()
            except Exception:
                pass
        text = self.tokenizer.decode(gen, skip_special=True).strip()
        # Never let the brain continue the training transcript into a new turn
        for stop in ("\nU:", "\nH:", "\nUser:", "\nAssistant:"):
            if stop in text:
                text = text.split(stop, 1)[0].strip()
        return text

    def reply_is_usable(self, text: str) -> bool:
        """Cheap sanity filter so the brain never shows garbage."""
        t = (text or "").strip()
        if len(t) < 4 or len(t) > 1200:
            return False
        printable = sum(1 for ch in t if ch.isprintable() or ch == "\n")
        if printable / max(1, len(t)) < 0.95:
            return False
        letters = sum(1 for ch in t if ch.isalnum() or "\u0980" <= ch <= "\u09FF")
        if letters / max(1, len(t)) < 0.45:
            return False
        return True

    # ------------------------------------------------------------ training data
    def collect_training_pairs(self, storage: Storage) -> list[tuple[str, str]]:
        pairs: list[tuple[str, str]] = []
        seen: set[tuple[str, str]] = set()

        def add(u: str, a: str) -> None:
            u, a = (u or "").strip(), (a or "").strip()
            if len(u) < 2 or len(a) < 2:
                return
            key = (u.lower(), a.lower())
            if key not in seen:
                seen.add(key)
                pairs.append((u, a))

        for d in SEED_DIALOGUES:
            add(d["q"], d["a"])
        for d in SKILL_DIALOGUES:
            add(d["q"], d["a"])
        for row in storage.read_jsonl("datasets/train.jsonl"):
            q = row.get("question") or row.get("prompt") or row.get("input")
            a = row.get("answer") or row.get("completion") or row.get("output")
            if q and a and len(str(a)) <= 600:
                add(str(q), str(a))
        for note in storage.read_jsonl("memory/notes.jsonl"):
            meta = note.get("meta") if isinstance(note, dict) else None
            if note.get("kind") == "qa" and isinstance(meta, dict):
                add(str(meta.get("question", "")), str(meta.get("answer", "")))
            elif note.get("kind") == "research" and isinstance(meta, dict):
                q = str(meta.get("question") or meta.get("query") or "")
                a = str(meta.get("answer") or "")
                if q and a and len(a) <= 600:
                    add(q, a)
        # Only recent chit-chat replies are useful; ignoring tool/research dumps keeps
        # training fast even after months of heavy use.
        for chat in storage.read_jsonl("chats/chats.jsonl", tail_lines=600):
            u, a = str(chat.get("user", "")).strip(), str(chat.get("assistant", "")).strip()
            mode = str(chat.get("mode") or "")
            if u and a and len(a) <= 360 and "Sources:**" not in a and mode in {"chat", ""} and not a.startswith(("⚠️", "Thinking")):
                add(u, a)
        return pairs

    # ------------------------------------------------------------ training helpers
    @staticmethod
    def _is_oom(exc: BaseException) -> bool:
        return "OutOfMemory" in type(exc).__name__ or "out of memory" in str(exc).lower()

    def _empty_cache(self) -> None:
        try:
            if self._torch is not None and self.device == "cuda" and self._torch.cuda.is_available():
                self._torch.cuda.empty_cache()
        except Exception:
            pass

    def _make_optimizer(self, torch: Any, lr: float) -> Any:
        """Fused AdamW on CUDA = fewer kernels, faster steps; plain AdamW fallback."""
        if self.device == "cuda":
            try:
                return torch.optim.AdamW(self.model.parameters(), lr=float(lr), weight_decay=0.01, fused=True)
            except Exception:
                pass
        return torch.optim.AdamW(self.model.parameters(), lr=float(lr), weight_decay=0.01)

    def _autocast(self, torch: Any) -> Any:
        """FP16 autocast on T4 Tensor Cores (~1.5-2x faster); float32 elsewhere."""
        if self.device != "cuda":
            return nullcontext()
        try:
            return torch.amp.autocast("cuda", dtype=torch.float16)
        except Exception:
            try:
                return torch.cuda.amp.autocast(dtype=torch.float16)
            except Exception:
                return nullcontext()

    def _new_grad_scaler(self, torch: Any) -> Any:
        if self.device != "cuda":
            return None
        try:
            return torch.amp.GradScaler("cuda")
        except Exception:
            try:
                return torch.cuda.amp.GradScaler()
            except Exception:
                return None

    @staticmethod
    def _make_batches(seqs: list[list[int]], bs: int, rng: random.Random) -> list[list[list[int]]]:
        """Length-bucketed batches: similar-length pairs go together, so padding waste
        stays tiny and the GPU processes ~2-3x more real tokens per second."""
        jittered = sorted(seqs, key=lambda s: len(s) + rng.random() * 16.0)
        batches = [jittered[i:i + bs] for i in range(0, len(jittered), bs)]
        rng.shuffle(batches)
        return batches

    def _optim_step(self, torch: Any, opt: Any, scaler: Any, chunk: list[list[int]]) -> float:
        ml = max(len(s) for s in chunk)
        xs: list[list[int]] = []
        ys: list[list[int]] = []
        for s in chunk:
            p = s + [PAD_ID] * (ml - len(s))
            xs.append(p[:-1])
            ys.append(p[1:])
        xb = torch.tensor(xs, dtype=torch.long, device=self.device)
        yb = torch.tensor(ys, dtype=torch.long, device=self.device)
        opt.zero_grad(set_to_none=True)
        with self._autocast(torch):
            _, loss = self.model(xb, yb)
        if scaler is not None:
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            opt.step()
        return float(loss.item())

    def _prepare_seqs(self, storage: Storage) -> tuple[list[tuple[str, str]], list[list[int]], dict[str, Any], int, int]:
        pairs = self.collect_training_pairs(storage)
        cfg = self.meta.get("config") or BRAIN_PRESETS[self.settings.brain_size]
        block_size = int(cfg["block_size"])
        # Keep only pairs that fit completely (question + full answer + EOS) in
        # the context window. Truncating a pair teaches the brain to never stop.
        seqs = [self.tokenizer.encode_pair(u, a) for u, a in pairs]
        seqs = [s for s in seqs if 4 <= len(s) <= block_size + 1]
        skipped_long = len(pairs) - len(seqs)
        return pairs, seqs, cfg, block_size, skipped_long

    def train(self, storage: Storage, epochs: int = 12, batch_size: int = 0, lr: float = 1e-3, max_steps: int = 500) -> dict[str, Any]:
        """Epoch-based training (batch_size=0 → auto = GPU-full batch)."""
        self.ensure_loaded()
        torch = self._torch
        if self.model is None or torch is None:
            raise RuntimeError(self._torch_error or "PyTorch is not available.")
        with self._io_lock:
            if self._training:
                raise RuntimeError("Training is already running — wait for it to finish or stop it first.")
        pairs, seqs, cfg, block_size, _ = self._prepare_seqs(storage)
        if not seqs:
            raise ValueError("No training pairs available.")
        base_steps = int(self.meta.get("steps") or 0)
        base_epochs = int(self.meta.get("epochs") or 0)
        base_examples = int(self.meta.get("examples_seen") or 0)
        self.model.train()
        opt = self._make_optimizer(torch, lr)
        scaler = self._new_grad_scaler(torch)
        vram_gb = float((self._gpu or {}).get("vram_gb") or 0.0)
        bs = auto_train_batch_size(vram_gb, self.device == "cuda", len(seqs)) if int(batch_size or 0) <= 0 else max(1, min(int(batch_size), len(seqs)))
        t0, steps_done, epochs_done, examples_seen, last_loss = time.time(), 0, 0, 0, None
        interrupted: BaseException | None = None
        self._training = True
        try:
            for _ in range(max(1, int(epochs))):
                epochs_done += 1
                pending: deque[list[list[int]]] = deque(self._make_batches(seqs, bs, random))
                while pending:
                    if max_steps > 0 and steps_done >= max_steps:
                        break
                    cur_batch: list[list[int]] | None = pending.popleft()
                    stepped = False
                    while cur_batch is not None:
                        try:
                            last_loss = self._optim_step(torch, opt, scaler, cur_batch)
                            stepped = True
                            break
                        except Exception as exc:
                            if self._is_oom(exc) and len(cur_batch) > 1:
                                mid = len(cur_batch) // 2
                                pending.appendleft(cur_batch[mid:])
                                pending.appendleft(cur_batch[:mid])
                                print(f"[HOLO Brain] GPU memory tight — batch split to {mid}+{len(cur_batch) - mid}, continuing.", flush=True)
                                cur_batch = None
                                self._empty_cache()
                                continue
                            raise
                    if not stepped:
                        continue
                    steps_done += 1
                    examples_seen += len(cur_batch or [])
                if max_steps > 0 and steps_done >= max_steps:
                    break
        except BaseException as exc:
            interrupted = exc
        finally:
            try:
                self.model.eval()
            except Exception:
                pass
            self.meta["steps"] = base_steps + steps_done
            self.meta["epochs"] = base_epochs + epochs_done
            self.meta["examples_seen"] = base_examples + examples_seen
            if last_loss is not None:
                self.meta["last_loss"] = round(last_loss, 4)
            saved = self.brain_path
            try:
                saved = self.save()
            except Exception as exc:
                print(f"[HOLO Brain] Final save warning: {type(exc).__name__}: {exc}", flush=True)
            self._training = False
            self.backup_to_cloud(storage)
            try:
                del opt
            except Exception:
                pass
            self._empty_cache()
        if interrupted is not None and not isinstance(interrupted, KeyboardInterrupt):
            raise interrupted
        res = {
            "status": "stopped_saved" if interrupted is not None else "trained",
            "pairs_used": len(seqs), "steps_added": steps_done,
            "total_steps": self.meta["steps"], "last_loss": self.meta["last_loss"],
            "elapsed_sec": round(time.time() - t0, 1), "brain_path": str(saved), "size_mb": self.file_size_mb(),
            "preset": preset_name_for_cfg(cfg), "params": self.param_count(), "batch_size": bs,
        }
        storage.append_jsonl("logs", {"created_at": utc_now(), **res}, filename="training.jsonl")
        return res

    def train_for_minutes(
        self,
        storage: Storage,
        minutes: float = 5.0,
        batch_size: int = 0,
        lr: float = 1e-3,
        save_every_sec: float = 10.0,
        progress_cb: Callable[[float, str], None] | None = None,
        drive_sync_sec: float = 45.0,
    ) -> dict[str, Any]:
        """Time-based GPU training with auto big-brain, autosave and clean interruption.

        - batch_size=0 → automatic full-GPU batch (T4: 64, OOM halves safely)
        - 10s fast local autosave + Google Drive sync every ~45s (and immediately on stop/finish)
        - Stopping the cell / Ctrl-C / closing the browser / session expiry never leaves
          an error state: the newest saved brain in Drive stays intact and the next run
          continues from the saved steps.
        """
        self.ensure_loaded()
        torch = self._torch
        if self.model is None or torch is None:
            raise RuntimeError(self._torch_error or "PyTorch is not available. Install torch or use the Colab runtime.")
        with self._io_lock:
            if self._training:
                raise RuntimeError("Training is already running — wait for it to finish or stop it first.")
        pairs, seqs, cfg, block_size, skipped_long = self._prepare_seqs(storage)
        if not seqs:
            raise ValueError("No training pairs available.")

        n_params = self.param_count()
        preset = preset_name_for_cfg(cfg)
        vram_gb = float((self._gpu or {}).get("vram_gb") or 0.0)
        is_cuda = self.device == "cuda"
        bs_auto = int(batch_size or 0) <= 0
        bs = auto_train_batch_size(vram_gb, is_cuda, len(seqs)) if bs_auto else max(1, min(int(batch_size), len(seqs)))
        duration = max(5.0, float(minutes) * 60.0)
        base_steps = int(self.meta.get("steps") or 0)
        base_epochs = int(self.meta.get("epochs") or 0)
        base_examples = int(self.meta.get("examples_seen") or 0)
        self.model.train()
        opt = self._make_optimizer(torch, lr)
        scaler = self._new_grad_scaler(torch)
        fast_path = self._fast_autosave_path()
        if is_cuda:
            try:
                torch.cuda.reset_peak_memory_stats()
            except Exception:
                pass

        t0 = time.time()
        deadline = t0 + duration
        last_save = t0
        last_drive = t0
        last_backup = t0
        last_log = t0
        last_progress_cb = t0
        steps_done = 0
        epochs_done = 0
        examples_seen = 0
        last_loss: float | None = None
        cur_lr = float(lr)
        interrupted: BaseException | None = None
        peak_vram = 0.0

        def sync_meta() -> None:
            self.meta["steps"] = base_steps + steps_done
            self.meta["epochs"] = base_epochs + epochs_done
            self.meta["examples_seen"] = base_examples + examples_seen
            if last_loss is not None:
                self.meta["last_loss"] = round(last_loss, 4)

        def drive_copy(src: Path) -> None:
            target = self.brain_path
            target.parent.mkdir(parents=True, exist_ok=True)
            fd, tmp_name = tempfile.mkstemp(prefix=".brain-", suffix=".pt", dir=str(target.parent))
            os.close(fd)
            try:
                shutil.copyfile(src, tmp_name)
                os.replace(tmp_name, target)
            finally:
                if os.path.exists(tmp_name):
                    try:
                        os.remove(tmp_name)
                    except OSError:
                        pass

        def checkpoint(sync_drive: bool = False) -> None:
            nonlocal last_drive, last_backup
            try:
                sync_meta()
                if fast_path is not None:
                    self.save(fast_path)
                    if sync_drive:
                        drive_copy(fast_path)
                        self.backup_to_cloud(storage)
                        last_drive = last_backup = time.time()
                else:
                    self.save(self.brain_path)
                    if sync_drive or time.time() - last_backup >= 60.0:
                        self.backup_to_cloud(storage)
                        last_backup = time.time()
                    if sync_drive:
                        last_drive = time.time()
            except Exception as exc:
                print(f"[HOLO Brain] Autosave warning: {type(exc).__name__}: {exc}", flush=True)

        def report(force_print: bool = False) -> None:
            nonlocal last_log, last_progress_cb
            now = time.time()
            elapsed = now - t0
            frac = min(1.0, elapsed / duration)
            if last_loss is not None:
                rate = steps_done / max(elapsed, 1e-6)
                msg = (
                    f"[HOLO Brain] {elapsed:5.1f}s / {duration:.0f}s | step={steps_done} ({rate:.2f}/s) | ep={epochs_done} | "
                    f"loss={last_loss:.4f} | lr={cur_lr:.6f} | batch={bs} | peakGPU={peak_vram:.1f}GB"
                )
            else:
                gpu_txt = f"{self._gpu.get('name')} {vram_gb:.1f}GB" if is_cuda else self.device
                msg = (
                    f"[HOLO Brain] starting | {len(seqs)} pairs | preset={preset} | params={n_params:,} | block={block_size} bytes | "
                    f"device={gpu_txt} | batch={bs}{' (auto)' if bs_auto else ''} | fp16={is_cuda} | fast_autosave={fast_path is not None}"
                )
            if force_print or now - last_log >= 5.0:
                print(msg, flush=True)
                last_log = now
            if progress_cb and (force_print or now - last_progress_cb >= 1.0):
                try:
                    progress_cb(frac, msg)
                except Exception:
                    pass
                last_progress_cb = now

        report(True)
        self._training = True
        try:
            while time.time() < deadline:
                batches = self._make_batches(seqs, bs, random)
                epochs_done += 1
                pending: deque[list[list[int]]] = deque(batches)
                while pending and time.time() < deadline:
                    cur_batch: list[list[int]] | None = pending.popleft()
                    stepped = False
                    while cur_batch is not None and time.time() < deadline:
                        elapsed = time.time() - t0
                        progress = min(1.0, elapsed / duration)
                        # 20-step linear warmup + cosine decay from lr down to 10% of lr
                        warmup = min(1.0, (steps_done + 1) / 20.0)
                        cur_lr = float(lr) * warmup * (0.1 + 0.45 * (1.0 + math.cos(math.pi * progress)))
                        for pg in opt.param_groups:
                            pg["lr"] = cur_lr
                        try:
                            last_loss = self._optim_step(torch, opt, scaler, cur_batch)
                            stepped = True
                            break
                        except Exception as exc:
                            if self._is_oom(exc) and len(cur_batch) > 1:
                                mid = len(cur_batch) // 2
                                pending.appendleft(cur_batch[mid:])
                                pending.appendleft(cur_batch[:mid])
                                print(f"[HOLO Brain] GPU memory tight — batch split to {mid}+{len(cur_batch) - mid}, continuing.", flush=True)
                                cur_batch = None
                                self._empty_cache()
                                continue
                            raise
                    if not stepped:
                        continue
                    steps_done += 1
                    examples_seen += len(cur_batch or [])
                    if is_cuda:
                        try:
                            peak_vram = max(peak_vram, round(torch.cuda.max_memory_allocated() / (1024 ** 3), 2))
                        except Exception:
                            pass
                    now = time.time()
                    if now - last_log >= 5.0:
                        report(True)
                    elif progress_cb and now - last_progress_cb >= 1.0:
                        report(False)
                    if now - last_save >= save_every_sec:
                        sync_drive = (now - last_drive >= drive_sync_sec)
                        checkpoint(sync_drive=sync_drive)
                        last_save = now
        except BaseException as exc:
            interrupted = exc
        finally:
            try:
                self.model.eval()
            except Exception:
                pass
            sync_meta()
            saved: Path | None = None
            try:
                saved = self.save()
                self.backup_to_cloud(storage)
            except Exception as exc:
                print(f"[HOLO Brain] Final save warning: {type(exc).__name__}: {exc}", flush=True)
                if fast_path is not None:
                    try:
                        self.save(fast_path)
                        saved = fast_path
                    except Exception:
                        pass
            if fast_path is not None:
                try:
                    if fast_path.exists():
                        fast_path.unlink()
                except OSError:
                    pass
            self._training = False
            if is_cuda:
                try:
                    peak_vram = max(peak_vram, round(torch.cuda.max_memory_allocated() / (1024 ** 3), 2))
                except Exception:
                    pass
            try:
                del opt
            except Exception:
                pass
            self._empty_cache()

        total_sec = round(time.time() - t0, 1)
        soft_stop = isinstance(interrupted, (KeyboardInterrupt, GeneratorExit, SystemExit)) or (
            interrupted is not None and type(interrupted).__name__ in {"CancelledError", "Cancelled"}
        )
        res = {
            "status": "stopped_saved" if soft_stop else ("interrupted" if interrupted is not None else "trained_timed"),
            "minutes_target": round(float(minutes), 2),
            "elapsed_sec": total_sec,
            "pairs_used": len(seqs),
            "pairs_skipped_long": skipped_long,
            "epochs_added": epochs_done,
            "steps_added": steps_done,
            "total_steps": self.meta["steps"],
            "last_loss": self.meta["last_loss"],
            "steps_per_sec": round(steps_done / max(total_sec, 1e-6), 2),
            "preset": preset,
            "params": n_params,
            "batch_size": bs,
            "batch_auto": bs_auto,
            "vram_peak_gb": peak_vram,
            "brain_path": str(saved or self.brain_path),
            "size_mb": self.file_size_mb(),
        }
        try:
            storage.append_jsonl("logs", {"created_at": utc_now(), **res}, filename="training.jsonl")
        except Exception:
            pass
        if interrupted is not None and not soft_stop:
            report(True)
            raise RuntimeError(f"Training stopped: {type(interrupted).__name__}: {interrupted}") from interrupted
        report(True)
        if soft_stop:
            print(f"[HOLO Brain] Stopped safely — progress saved in Google Drive: {res['brain_path']} | steps={res['total_steps']} | loss={res['last_loss']}", flush=True)
        else:
            print(f"[HOLO Brain] Done! {res}", flush=True)
        return res
