"""Custom UTF-8 Byte-Level Tokenizer (100% from scratch, zero <unk> tokens)."""

from __future__ import annotations

PAD_ID = 0
BOS_ID = 1
EOS_ID = 2
SEP_ID = 3
BYTE_OFFSET = 4
VOCAB_SIZE = BYTE_OFFSET + 256


class ByteTokenizer:
    vocab_size: int = VOCAB_SIZE
    pad_id: int = PAD_ID
    bos_id: int = BOS_ID
    eos_id: int = EOS_ID

    def encode(self, text: str, add_bos: bool = False, add_eos: bool = False) -> list[int]:
        raw = (text or "").encode("utf-8", errors="ignore")
        ids = [b + BYTE_OFFSET for b in raw]
        if add_bos:
            ids = [BOS_ID] + ids
        if add_eos:
            ids = ids + [EOS_ID]
        return ids

    def encode_pair(self, user_text: str, assistant_text: str) -> list[int]:
        prompt = f"U: {(user_text or '').strip()}\nH: "
        reply = (assistant_text or "").strip()
        return [BOS_ID] + self.encode(prompt) + self.encode(reply) + [EOS_ID]

    def decode(self, ids: list[int], skip_special: bool = True) -> str:
        buf = bytearray()
        for tid in ids:
            if tid == EOS_ID and skip_special:
                break
            if tid >= BYTE_OFFSET:
                val = tid - BYTE_OFFSET
                if 0 <= val <= 255:
                    buf.append(val)
        return buf.decode("utf-8", errors="ignore")
