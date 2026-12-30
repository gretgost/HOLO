# HOLO — Human-Like Personal AI (100% From Scratch)

**HOLO** is a personal AI assistant that lives entirely in the cloud — **Google Colab + Google Drive**.
No OpenAI, no Gemini, no Claude, no Hugging Face, no external AI API, no pretrained weights.
The brain is a **MiniGPT transformer written from scratch in PyTorch**, trained on the user's own data with the Colab GPU.

> Creator: **arafat54010** · GitHub: [@gretgost](https://github.com/gretgost)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/gretgost/HOLO/blob/main/HOLO_Cloud_v3.ipynb)

---

## ✨ Highlights

- 🧠 **Own MiniGPT brain (from scratch):** token + positional embeddings, RMSNorm, causal multi-head self-attention with `F.scaled_dot_product_attention`, KV-cache decoding, SwiGLU feed-forward, weight-tied LM head.
- 🔤 **Byte-level tokenizer:** 256 byte tokens + special tokens → Bangla, Banglish, English, emoji and code work out of the box with **no external tokenizer**.
- 📈 **Auto Big Brain:** picks the largest model that fits the runtime GPU automatically:

  | Preset | d_model | heads | layers | block | Parameters |
  |---|---|---|---|---|---|
  | `tiny` | 128 | 4 | 4 | 192 | 861,824 |
  | `small` | 192 | 6 | 6 | 384 | 2,780,352 |
  | `medium` | 256 | 8 | 6 | 448 | 5,001,472 |
  | `large` | 384 | 6 | 8 | 576 | 14,483,328 |
  | `xl` | 512 | 8 | 10 | 576 | **32,059,904** |
  | `xxl` | 640 | 10 | 12 | 576 | **60,024,960** |

  On a free **T4 (15.8 GB)** it automatically builds `xl` (32M+ params) and keeps going up to `xxl` on bigger GPUs.
- ⚡ **Full-GPU training:** FP16 autocast + GradScaler (Tensor Cores), fused AdamW, TF32, SDPA memory-efficient attention, **Auto Batch** (T4 → 64, OOM automatically halves the batch and continues), length-bucketed batches (less padding waste), 20-step warmup + cosine decay, gradient clipping.
- 💾 **Cloud-first & crash-safe:** every 10 s a fast local autosave, every ~45 s synced to Google Drive; final save + safety backup on finish/stop/Ctrl-C. Old checkpoints are **archived, never deleted** (`MyAI/brain_backup/archive/`). Learned Q&A and memory stay in Drive even when the brain upgrades to a bigger size.
- 📚 **Learns from you:** teach Q&A, profile memory, chat history, notes, PDFs/documents, built-in "Skills PDF" generation, and a large offline seed dataset (maths, reasoning, empathy, Banglish phonetics, daily-life skills).
- 🛠️ **Non-AI tools:** live web research (DuckDuckGo + Wikipedia + Trafilatura), calculator/math tool, dictionary lookup, reminders, research notes — all free, no AI API.
- 🛡️ **Privacy guard:** refuses to store passwords, OTPs, PINs, card numbers or API keys.
- 🖥️ **Gradio web UI:** Chat, Teach, Memory, Brain (status + cloud training), Skills PDF, Tools — runs from a single Colab cell with a public Gradio link.

---

## 🏗️ Architecture

```
                 ┌──────────────────────── Gradio Web UI (app.py) ────────────────────────┐
                 │   Chat · Teach · Memory · Brain (Cloud Training) · Skills PDF · Tools  │
                 └───────────────────────────────────┬────────────────────────────────────┘
                                                     │
                                ┌────────────────────┴────────────────────┐
                                │           MyAI Assistant (assistant.py) │
                                │  routing · teaching · memory · humanizer│
                                └───┬─────────────┬─────────────┬─────────┘
                                    │             │             │
                   ┌────────────────┴──┐  ┌───────┴──────┐  ┌───┴─────────────┐
                   │  MyAIBrain        │  │ MemoryStore  │  │ WebResearcher   │
                   │  MiniGPT (torch)  │  │ Q&A · profile│  │ ddgs/wikipedia  │
                   │  byte tokenizer   │  │ chats · docs │  │ trafilatura     │
                   └────────┬──────────┘  └───────┬──────┘  └─────────────────┘
                            │                     │
                     Google Drive (MyAI/) ─────────┘
                     ├── body/holo_brain.pt          (brain checkpoint)
                     ├── body/*.py                   (code backup)
                     ├── brain_backup/               (safety copy + archive/)
                     ├── memory / datasets / logs    (JSONL)
                     └── skills_pdf/                 (generated PDFs)
```

**Model details**

- Causal decoder-only transformer, context length up to 576 bytes (`xl`)
- `RMSNorm` → `qkv` → SDPA causal attention → residual → `RMSNorm` → `SwiGLU` → residual
- Weight-tied embedding / LM head, GPT-style scaled initialization (`std=0.02`, residual scaled by `1/sqrt(2·layers)`) → initial loss ≈ `ln(260)` ≈ 5.56, stable from step 1
- Sampling: temperature + top-k + repetition penalty, KV-cached generation

---

## 🚀 Quick Start (Google Colab)

1. Open **`HOLO_Cloud_v3.ipynb`** in Colab (button above) — or use your own Drive copy.
2. Run the cells in order:
   - **Section 1** — install non-AI packages (`gradio`, `ddgs`, `trafilatura`, `rapidfuzz`, `pypdf`, `fpdf2`)
   - **Section 2** — mount Google Drive (everything is stored in `MyDrive/MyAI/`)
   - **Section 3** — generate all `myai/*.py` modules into `/content/myai` and Drive `MyAI/body`
   - **Section 5** — train the brain (`TRAIN_MINUTES = 30` by default; GPU runtime recommended)
   - **Section 7** — ⚡ one-click restart: sets up everything and launches the Gradio UI with a public link
3. While training: watch `steps/s`, loss and `peakGPU` in the log. Stop any time — progress is saved safely.
4. In the UI open **🧠 Brain** tab to change minutes (1–240), learning rate, and press **Train on Cloud GPU**.

### One-click restart cell (after a runtime reset)

The restart cell in section 7 remounts Drive, restores code from `MyAI/body` if `/content/myai` is empty, sets `MYAI_BRAIN_SIZE=auto`, and launches the UI. Your brain, memory, chats and taught Q&A are loaded straight from Drive.

### Environment variables (optional)

| Variable | Default | Meaning |
|---|---|---|
| `MYAI_BRAIN_SIZE` | `auto` | `auto` or one of `tiny / small / medium / large / xl / xxl` |
| `MYAI_BRAIN_FILE` | `holo_brain.pt` | checkpoint file name inside `MyAI/body/` |
| `MYAI_MAX_NEW_TOKENS` | `320` | maximum generated bytes per reply |
| `MYAI_TEMPERATURE` | `0.8` | sampling temperature |
| `MYAI_TOP_K` | `40` | top-k sampling |
| `MYAI_DATA_DIR` | auto (`MyDrive/MyAI` on Colab) | data folder override |
| `MYAI_SHARE` | `1` | create a public Gradio share link |

---

## 🧪 Tests

Two offline checks live in the development workspace (`work/`):

- `local_robustness_check.py` — static invariants: 35-cell notebook build, presets, auto VRAM resolution, auto batch sizes, restart cell contents, status fields.
- `local_torch_check.py` — real CPU-PyTorch checks: KV-cache logits == full forward, strictly causal attention, training step + loss sanity, checkpoint/backup/training-log writes, generate path, auto-upgrade `small → xl` archives old checkpoints and keeps learned Q&A.

---

## 📁 Repository Structure

```
HOLO_Cloud_v3.ipynb      # single-file Colab notebook (35 cells, builds everything)
myai/
  brain.py               # MiniGPT from scratch, SDPA + KV cache, training, autosave, auto-upgrade
  config.py              # presets, GPU detection, auto brain size / auto batch, settings
  tokenizer.py           # byte-level tokenizer (VOCAB_SIZE=260)
  assistant.py           # chat pipeline, teaching, memory, tools, humanizer
  app.py                 # Gradio UI (Chat / Teach / Memory / Brain / Skills / Tools)
  storage.py             # cloud-first storage (Drive on Colab, local fallback)
  memory.py              # profile, Q&A memory, chats, secret guard
  research.py            # free web research (ddgs + wikipedia + trafilatura)
  math_tool.py           # safe arithmetic / percentage / discount calculations
  decoder.py             # Banglish phonetic decoder + free dictionary lookup
  emotion.py             # emotion detection + empathetic replies
  humanizer.py           # Banglish / Bangla style humanizer
  knowledge.py           # document / PDF ingestion into memory
  normal_tools.py        # notes, reminders, notes search
  skills_pdf.py          # Skills PDF generation (fpdf2)
  skills_seed.py         # built-in skills handbook dialogues
  holo_seed.py           # built-in seed dialogues (maths, reasoning, empathy, ...)
  selftest.py            # built-in self test
  __init__.py
LICENSE
requirements.txt
.gitignore
```

---

## ⚠️ Honest Notes & Limitations

- HOLO's brain is a **small from-scratch transformer** (0.8M–60M parameters), not a giant LLM. It improves with your data and training steps; factual answers rely on taught Q&A, memory, seed knowledge and the non-AI web research tools.
- Web research uses only free, non-AI sources (DuckDuckGo, Wikipedia, Trafilatura).
- Free Colab GPU availability depends on Google's quota; without GPU the app still works in CPU mode with the `small` preset.
- Never commit your `MyAI/` Drive folder, brain checkpoints, personal memory or datasets to Git.

---

## 🇧🇩 বাংলায় সংক্ষেপে

**HOLO** হলো ১০০% নিজের বানানো পার্সোনাল AI অ্যাসিস্ট্যান্ট — কোনো OpenAI/Gemini/Claude API নেই, কোনো pretrained model নেই। এর Brain হলো PyTorch-এ স্ক্র্যাচ থেকে লেখা **MiniGPT** (RMSNorm + Causal SDPA Attention + KV-cache + SwiGLU)।

- **Auto Big Brain:** T4 GPU পেলে নিজে থেকেই `xl` (৩.২ কোটি প্যারামিটার) বানায়; বড় GPU-তে `xxl` (৬ কোটি) পর্যন্ত।
- **Full GPU Training:** FP16 Tensor Cores, Fused AdamW, SDPA, Auto Batch (T4-এ 64, OOM হলে অর্ধেক), Length Bucketing, Warmup + Cosine LR।
- **সব داده Google Drive-তে:** Brain, ব্যাকআপ, শেখানো Q&A, মেমোরি, চ্যাট — Colab বন্ধ করলেও সব থাকে। পুরনো Brain মুছে না গিয়ে `brain_backup/archive/`-এ জমা থাকে।
- **Crash-safe autosave:** প্রতি ১০ সেকেন্ডে autosave, ~৪৫ সেকেন্ডে Drive sync; Stop/Ctrl-C করলেও শেষ সেভ করা Brain ঠিক থাকে।
- **ব্যবহার:** `HOLO_Cloud_v3.ipynb` খুলুন → ২ নম্বর সেলে Drive mount → ৫ নম্বর সেলে ট্রেনিং (ডিফল্ট ৩০ মিনিট) → ৭ নম্বর সেলে ⚡ এক-ক্লিক রিস্টার্ট → Gradio লিংকে চ্যাট।

---

## 📜 License

MIT License — see [LICENSE](LICENSE).

Made with ❤️ from scratch by **arafat54010**.
