"""Gradio Streaming UI for HOLO (Creator: arafat54010 — Zero External AI, Zero API).

Everything lives in Google Drive cloud storage on Colab:
- Brain checkpoint: MyDrive/MyAI/body/holo_brain.pt (+ safety copy in MyDrive/MyAI/brain_backup/)
- Memory, chats, research, datasets, skills PDFs and body code: MyDrive/MyAI/
"""

from __future__ import annotations

import inspect
from pathlib import Path
from typing import Any

from .assistant import MyAI
from .brain import MyAIBrain
from .config import Settings, resolve_brain_path, resolve_data_dir
from .knowledge import ingest_files
from .memory import MemoryStore
from .research import WebResearcher
from .skills_pdf import ensure_skills_pdfs, pdf_summary, skills_dir
from .skills_seed import HANDBOOK_CHAPTERS, SKILL_DIALOGUES
from .storage import Storage


def build_assistant(settings: Settings | None = None) -> MyAI:
    settings = settings or Settings.from_env()
    data_dir = resolve_data_dir(settings)
    brain_path = resolve_brain_path(settings)
    data_dir.mkdir(parents=True, exist_ok=True)
    storage = Storage(data_dir)
    copied = storage.backup_body(Path(__file__).resolve().parent)
    print(f"[HOLO] Creator: {settings.creator_name} | External AI/API: NONE")
    print(f"[HOLO] Cloud Storage (body + info): {data_dir} ({copied} body files synced)")
    print(f"[HOLO] Cloud Brain file: {brain_path}")

    memory = MemoryStore(storage, min_score=settings.memory_min_score)
    researcher = WebResearcher(settings)
    # The brain + its safety copy both live in Drive. If the main file is missing
    # or corrupted, MyAIBrain automatically restores it from the backup.
    backup = data_dir / "brain_backup" / brain_path.name
    brain = MyAIBrain(settings, brain_path, backup_path=backup)
    assistant = MyAI(settings, storage, memory, researcher, brain)
    try:
        pdf_res = ensure_skills_pdfs(storage, memory, ingest=True)
        new_chunks = sum(1 for item in (pdf_res.get("ingested") or []) if item.get("status") == "ingested")
        print(f"[HOLO] Skills PDFs: {len(pdf_res.get('files') or {})} files in {pdf_res.get('dir')} | new chunks learned: {new_chunks}")
        for err in pdf_res.get("errors") or []:
            print(f"[HOLO] Skills PDF warning: {err}")
    except Exception as exc:
        print(f"[HOLO] Skills PDF setup warning: {type(exc).__name__}: {exc}")
    try:
        st = brain.status()
        print(
            f"[HOLO] Brain preset={st.get('preset')} | params={st.get('params', 0):,} | device={st.get('device')} | "
            f"steps={st.get('steps')} | loss={st.get('last_loss')} | auto_batch={st.get('auto_batch')}"
        )
    except Exception as exc:
        print(f"[HOLO] Brain status warning: {type(exc).__name__}: {exc}")
    print(f"[HOLO] Memory notes: {len(memory)} | Training pairs: {len(brain.collect_training_pairs(storage))}")
    return assistant


def _format_status(assistant: MyAI) -> str:
    st = assistant.brain.status()
    pairs = len(assistant.brain.collect_training_pairs(assistant.storage))
    pdfs = sorted(p.name for p in skills_dir(assistant.storage).glob("*.pdf"))
    doc_notes = sum(1 for n in assistant.memory._load() if n.get("kind") == "document") if hasattr(assistant.memory, "_load") else 0
    backup = st.get("backup_path") or "—"
    backup_exists = "✅ আছে" if backup != "—" and Path(backup).exists() else "এখনো নেই"
    dev = str(st.get("device") or "—")
    if dev == "cuda" and st.get("gpu_name"):
        dev = f"CUDA — {st['gpu_name']} ({st.get('vram_gb', 0)} GB), Tensor Cores + FP16 ON"
    return (
        f"### 🧠 HOLO Brain (Google Drive Cloud)\n"
        f"- **Name / Creator:** `{assistant.settings.assistant_name}` by `{assistant.settings.creator_name}`\n"
        f"- **External AI / API:** `NONE (100% নিজের তৈরি)`\n"
        f"- **Brain Size:** `{st.get('preset', '?')}` | **Parameters:** `{st['params']:,}` | **Context Block:** `{st.get('block_size', 0)} bytes`\n"
        f"- **Steps:** `{st['steps']}` | **Epochs:** `{st.get('epochs', 0)}` | **Loss:** `{st['last_loss']}` | **File:** `{st['size_mb']} MB`\n"
        f"- **Device:** `{dev}` | **Auto Batch:** `{st.get('auto_batch', '—')}`\n"
        f"- **Brain File (Drive):** `{st['brain_path']}`\n"
        f"- **Cloud Safety Backup:** `{backup}` — {backup_exists}\n"
        f"- **Brain Ready?:** `{'হ্যাঁ ✅' if st['ready_to_generate'] else 'Warming up 🌱'}`\n\n"
        f"### ☁️ Cloud Storage (Google Drive — সব কিছু এখানেই সেভ থাকে)\n"
        f"- **Folder:** `{assistant.storage.root}`\n"
        f"- **Memory Notes:** `{len(assistant.memory)}` (document chunks: `{doc_notes}`) | **Training Pairs:** `{pairs}`\n"
        f"- **Skills PDF:** {', '.join(f'`{p}`' for p in pdfs) if pdfs else 'এখনো তৈরি হয়নি'}\n"
        f"- **সব ডেটা ক্লাউডে সেভ:** শেখানো Q&A, প্রোফাইল, চ্যাট, Brain — Colab বন্ধ করলেও সব Google Drive-এ থেকে যায়"
    )


def _skills_tab_md(assistant: MyAI) -> str:
    chapters = "\n".join(f"{i}. **{c['title']}** — {c.get('bangla_title', '')}" for i, c in enumerate(HANDBOOK_CHAPTERS, 1))
    sdir = skills_dir(assistant.storage)
    pdfs = sorted(sdir.glob("*.pdf"))
    pdf_lines = "\n".join(f"- `{p.name}` ({round(p.stat().st_size / 1024)} KB)" for p in pdfs) if pdfs else "- এখনো PDF তৈরি হয়নি, নিচের বাটনে চাপো।"
    return (
        "### 📚 HOLO Best-Skills PDF\n"
        "এই PDF গুলো Google Drive-এর `MyAI/skills_pdf/` ফোল্ডারে সেভ থাকে এবং HOLO-র Cloud মেমোরিতে শেখানো হয়।\n\n"
        f"**PDF ফাইল:**\n{pdf_lines}\n\n"
        f"**Skill Q&A ডেটাসেট:** `{len(SKILL_DIALOGUES)}` টি প্রশ্ন-উত্তর (বাংলা, Banglish, English) — মেমোরি + Brain ট্রেনিং দুটোতেই ব্যবহার হয়।\n\n"
        f"**Handbook অধ্যায়গুলো:**\n{chapters}"
    )


def create_app(assistant: MyAI):
    import gradio as gr

    chatbot_kwargs: dict[str, Any] = {"label": f"{assistant.settings.assistant_name} — Human-Like Chat", "height": 520}
    chatbot_params = inspect.signature(gr.Chatbot.__init__).parameters
    if "type" in chatbot_params:
        chatbot_kwargs["type"] = "messages"
    if "allow_tags" in chatbot_params:
        chatbot_kwargs["allow_tags"] = False
    # Gradio 5 needs type="messages"; Gradio 6+ always uses the messages format.
    use_messages = ("type" not in chatbot_params) or chatbot_kwargs.get("type") == "messages"

    gr_major = 5
    try:
        gr_major = int(str(getattr(gr, "__version__", "5")).split(".")[0])
    except Exception:
        pass
    blocks_kwargs: dict[str, Any] = {"title": f"{assistant.settings.assistant_name} by {assistant.settings.creator_name}"}
    if gr_major < 6:
        blocks_kwargs["theme"] = gr.themes.Soft()
    with gr.Blocks(**blocks_kwargs) as demo:
        gr.Markdown(
            f"# {assistant.settings.assistant_name} — Created by **{assistant.settings.creator_name}**\n"
            "১০০% নিজের তৈরি AI (Zero External AI · Zero API) | 🧮 ক্যালকুলেটর · 📚 Best Skills · 🔎 রিসার্চ · 🧠 নিজের Brain | "
            "**Brain + Memory + Body — সব Google Drive Cloud-এ**, কোনো PC লাগে না।"
        )

        with gr.Tab("💬 চ্যাট"):
            chatbot = gr.Chatbot(**chatbot_kwargs)
            with gr.Row():
                msg = gr.Textbox(placeholder="Banglish, বাংলা বা English-এ লিখো... (যেমন: 20% discount on 1500 / active recall ki? /amar nam Rahim)", scale=5, show_label=False, lines=1)
                send_btn = gr.Button("পাঠাও", variant="primary", scale=1)
            with gr.Row():
                deep_research = gr.Checkbox(label="🔎 সরাসরি ওয়েব রিসার্চ", value=False)
                upload_files = gr.File(label="📄 ফাইল শেখাও (txt, md, pdf)", file_count="multiple", file_types=[".txt", ".md", ".pdf"], type="filepath")
                clear_btn = gr.Button("🧹 ক্লিয়ার", scale=0)
            gr.Examples(
                examples=[
                    "20% discount on 1500",
                    "simple interest on 5000 at 10% for 2 years",
                    "solve x^2 - 5x + 6 = 0",
                    "active recall ki?",
                    "bhalo pore mon boshke na ki korbo?",
                    "বাংলাদেশের রাজধানী কী?",
                    "kemon aso?",
                    "amar nam ki?",
                ],
                inputs=msg,
                label="⚡ এক ক্লিকে টেস্ট করো",
            )

            def on_send(user_msg: str, history: list[Any] | None, do_res: bool, files: Any):
                base_hist = list(history or [])

                def make_history(text: str, reply: str) -> list[Any]:
                    h = list(base_hist)
                    if use_messages:
                        h.append({"role": "user", "content": text})
                        h.append({"role": "assistant", "content": reply})
                    else:
                        h.append((text, reply))
                    return h

                notes: list[str] = []
                if files:
                    try:
                        items = files if isinstance(files, (list, tuple)) else [files]
                        for item in ingest_files(assistant.storage, assistant.memory, items):
                            notes.append(f"📄 {item.get('filename')}: {item.get('message')}")
                    except Exception as exc:
                        notes.append(f"⚠️ ফাইল পড়তে সমস্যা: {type(exc).__name__}: {exc}")
                text = (user_msg or "").strip()
                if not text:
                    reply = "\n".join(notes) if notes else "Arey bolo, ami shunchi! 😊"
                    yield "", make_history(text, reply), None
                    return

                last_reply = "⚠️ উত্তর দিতে গিয়ে একটু সমস্যা হয়েছে, আবার চেষ্টা করো।"
                yielded = False
                try:
                    for step in assistant.answer_stream(text, history=base_hist, force_research=bool(do_res)):
                        reply = step.text
                        if notes and step.mode != "thinking":
                            reply += "\n\n" + "\n".join(notes)
                        last_reply = reply
                        yielded = True
                        yield "", make_history(text, reply), None
                except Exception as exc:
                    last_reply = f"⚠️ {type(exc).__name__}: {exc}"
                    print(f"[HOLO UI] Chat error: {type(exc).__name__}: {exc}", flush=True)
                if not yielded or last_reply.startswith("⚠️"):
                    yield "", make_history(text, last_reply), None

            send_btn.click(on_send, [msg, chatbot, deep_research, upload_files], [msg, chatbot, upload_files])
            msg.submit(on_send, [msg, chatbot, deep_research, upload_files], [msg, chatbot, upload_files])
            clear_btn.click(lambda: [], None, chatbot)

        with gr.Tab("📚 Skills PDF"):
            skills_md = gr.Markdown(value=_skills_tab_md(assistant))
            pdf_btn = gr.Button("📄 Skills PDF বানাও ও শিখে নাও (Handbook + Formula + Q&A)", variant="primary")
            pdf_out = gr.Textbox(label="ফলাফল", interactive=False, lines=6)
            pdf_files_out = gr.File(label="PDF ডাউনলোড (চাইলে)", file_count="multiple", type="filepath")

            def do_skills_pdf():
                res = ensure_skills_pdfs(assistant.storage, assistant.memory, ingest=True)
                paths = [p for p in (res.get("files") or {}).values() if Path(p).exists()]
                return _skills_tab_md(assistant), "📚 Skills PDF রেডি!\n\n" + pdf_summary(res), paths

            pdf_btn.click(do_skills_pdf, None, [skills_md, pdf_out, pdf_files_out])

        with gr.Tab("🧠 Brain (Cloud ট্রেনিং)"):
            status_md = gr.Markdown(value=_format_status(assistant))
            refresh_btn = gr.Button("🔄 স্ট্যাটাস রিফ্রেশ")
            with gr.Row():
                mins_in = gr.Slider(minimum=1, maximum=240, step=1, value=30, label="⏱️ ট্রেনিং সময় (মিনিট, ১–২৪০ = ৪ ঘণ্টা পর্যন্ত)")
                lr_in = gr.Number(value=0.001, label="Learning Rate")
                train_btn = gr.Button("🚀 Cloud-এ ফুল GPU ট্রেন করো (Auto Batch)", variant="primary")
            gr.Markdown(
                "⚡ **Auto Big Brain:** GPU পেলে নিজে থেকেই সবচেয়ে বড় Brain বেছে নেয় (T4 → `xl`, ৩ কোটি+ প্যারামিটার, ০ প্রিট্রেইনড ওয়েট)। "
                "FP16 Tensor Cores + Fused AdamW + SDPA + Auto Batch (T4: 64, OOM হলে নিজে থেকেই অর্ধেক করে) + Length Bucketing — GPU-র পুরো শক্তি ব্যবহার হয়। "
                "ট্রেনিং চলাকালে প্রতি **১০ সেকেন্ডে** দ্রুত অটো-সেভ আর প্রায় **৪৫ সেকেন্ডে** Google Drive-এ কপি হয় (Stop/শেষ হলে সাথে সাথে Drive-এ সেভ)। "
                "আপনার শেখানো সব Q&A/মেমোরি Drive-তে আলাদা থাকে — Brain বড় হলেও কিছু মুছবে না।"
            )
            train_out = gr.Textbox(label="ট্রেনিং ফলাফল", interactive=False, lines=4)
            with gr.Row():
                save_btn = gr.Button("💾 এখনই Google Drive-এ সেভ করো")
                restore_btn = gr.Button("♻️ Cloud ব্যাকআপ থেকে রিস্টোর করো")
            backup_out = gr.Textbox(label="Cloud ব্যাকআপ স্ট্যাটাস", interactive=False)

            def do_train(minutes: float, lr: float, progress=gr.Progress()):
                progress(0.0, desc="Cloud ট্রেনিং শুরু হচ্ছে...")

                def cb(frac: float, msg: str) -> None:
                    progress(max(0.0, min(1.0, float(frac))), desc=msg[:120])

                try:
                    res = assistant.brain.train_for_minutes(
                        assistant.storage,
                        minutes=float(minutes or 30),
                        batch_size=0,  # 0 = auto full-GPU batch (OOM-safe)
                        lr=float(lr or 1e-3),
                        save_every_sec=10.0,
                        drive_sync_sec=45.0,
                        progress_cb=cb,
                    )
                    progress(1.0, desc="সেভ সম্পন্ন ✅")
                    stopped = res.get("status") == "stopped_saved"
                    icon = "⏸️ থেমে গেছে, তবু সব সেভ আছে" if stopped else "✅ Cloud ট্রেনিং সম্পন্ন"
                    msg_txt = (
                        f"{icon}! {res['elapsed_sec']}s | {res['steps_added']} steps ({res.get('steps_per_sec', 0)}/s) | "
                        f"Pairs: {res['pairs_used']} (long skipped: {res.get('pairs_skipped_long', 0)}) | Epochs+: {res['epochs_added']} | "
                        f"Total steps: {res['total_steps']} | Loss: {res['last_loss']}\n"
                        f"🧠 Preset: {res.get('preset')} ({int(res.get('params') or 0):,} params) | Batch: {res.get('batch_size')}{' (auto)' if res.get('batch_auto') else ''} | "
                        f"Peak GPU: {res.get('vram_peak_gb', 0)} GB | Size: {res['size_mb']} MB\n"
                        f"💾 সেভ হয়েছে: {res['brain_path']}"
                    )
                except Exception as exc:
                    st = assistant.brain.status()
                    msg_txt = (
                        f"⚠️ {type(exc).__name__}: {exc}\n"
                        f"আগের সেভ করা Brain ঠিক আছে → steps: {st.get('steps')} | file: {st.get('brain_path')}"
                    )
                return msg_txt, _format_status(assistant)

            def do_save():
                try:
                    path = assistant.brain.save()
                    assistant.brain.backup_to_cloud(assistant.storage)
                    msg_txt = f"💾 Google Drive-এ সেভ ও ব্যাকআপ সম্পন্ন: `{path}`"
                except Exception as exc:
                    msg_txt = f"⚠️ সেভ করা যায়নি — {type(exc).__name__}: {exc}"
                return msg_txt, _format_status(assistant)

            def do_restore():
                try:
                    backup = assistant.storage.root / "brain_backup" / assistant.brain.brain_path.name
                    if not backup.exists():
                        return "Cloud ব্যাকআপ এখনো নেই।", _format_status(assistant)
                    assistant.brain.load_from_file(backup)
                    return f"♻️ Cloud ব্যাকআপ থেকে রিস্টোর হয়েছে: `{backup}`", _format_status(assistant)
                except Exception as exc:
                    return f"⚠️ রিস্টোর করা যায়নি — {type(exc).__name__}: {exc}", _format_status(assistant)

            refresh_btn.click(lambda: _format_status(assistant), None, status_md)
            try:
                train_btn.click(do_train, [mins_in, lr_in], [train_out, status_md], concurrency_limit=1)
            except TypeError:
                train_btn.click(do_train, [mins_in, lr_in], [train_out, status_md])
            save_btn.click(do_save, None, [backup_out, status_md])
            restore_btn.click(do_restore, None, [backup_out, status_md])

        with gr.Tab("📚 শেখানো / Bulk Train"):
            bulk_in = gr.Textbox(lines=8, placeholder="প্রশ্ন => উত্তর (প্রতি লাইনে একটি)", label="একসাথে অনেক Q&A শেখাও")
            bulk_btn = gr.Button("➕ সবগুলো শেখাও", variant="primary")
            bulk_out = gr.Textbox(label="ফলাফল", interactive=False)

            def do_bulk(text: str):
                n = 0
                for line in (text or "").splitlines():
                    if "=>" in line:
                        res = assistant._teach(line)
                        if res.mode == "teach" and "শিখে নিলাম" in res.text:
                            n += 1
                return f"✅ {n}টা প্রশ্ন-উত্তর Cloud মেমোরিতে সেভ হয়েছে! (Brain-এ বসাতে Brain ট্যাবে Train চাপো)"

            bulk_btn.click(do_bulk, bulk_in, bulk_out)

    return demo


def main() -> None:
    settings = Settings.from_env()
    assistant = build_assistant(settings)
    app = create_app(assistant)
    print("[HOLO] Launching Gradio streaming UI...")
    try:
        queue = app.queue(default_concurrency_limit=4)
    except Exception:
        queue = app.queue()
    try:
        queue.launch(share=settings.share_ui, debug=False)
    except Exception as exc:
        if settings.share_ui:
            print(f"[HOLO] Share failed ({exc}); launching local.")
            queue.launch(share=False, debug=False)
        else:
            raise


if __name__ == "__main__":
    main()
