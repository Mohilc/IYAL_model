"""Compact UTF-8 byte-level tokenizer (256 raw byte values + 4 special tokens = 260 vocab)."""

from __future__ import annotations

from dataclasses import dataclass


PAD_ID = 256
BOS_ID = 257
EOS_ID = 258
UNK_ID = 259
VOCAB_SIZE = 260

SPECIAL_TOKENS = {
    "<pad>": PAD_ID,
    "<bos>": BOS_ID,
    "<eos>": EOS_ID,
    "<unk>": UNK_ID,
}
ID_TO_SPECIAL = {v: k for k, v in SPECIAL_TOKENS.items()}


@dataclass(frozen=True)
class ByteTokenizer:
    """Lossless byte tokenizer over UTF-8 code units 0..255 plus 4 special control IDs."""

    vocab_size: int = VOCAB_SIZE
    pad_id: int = PAD_ID
    bos_id: int = BOS_ID
    eos_id: int = EOS_ID
    unk_id: int = UNK_ID

    def encode(self, text: str, add_bos: bool = False, add_eos: bool = False) -> list[int]:
        ids: list[int] = [self.bos_id] if add_bos else []
        ids.extend(text.encode("utf-8"))
        if add_eos:
            ids.append(self.eos_id)
        return ids

    def format_prompt(self, prompt: str) -> str:
        return f"U:{prompt}\nA:"

    def encode_episode(self, prompt: str, response: str, ctx_len: int = 64) -> tuple[list[int], int]:
        """Encode `<bos>U:{prompt}\\nA:{response}<eos>` and return `(ids, answer_start_idx)`.

        Raises ValueError if the full sequence exceeds `ctx_len` so episodes never silently truncate.
        """
        prefix_str = self.format_prompt(prompt)
        prefix_ids = [self.bos_id, *prefix_str.encode("utf-8")]
        answer_start = len(prefix_ids)
        resp_ids = [*response.encode("utf-8"), self.eos_id]
        full_ids = prefix_ids + resp_ids
        if len(full_ids) > ctx_len:
            raise ValueError(
                f"Episode exceeds ctx_len={ctx_len} ({len(full_ids)} tokens): prompt={prompt!r}, resp={response!r}"
            )
        return full_ids, answer_start

    def decode(self, ids: list[int], skip_specials: bool = True) -> str:
        raw = bytearray()
        for tid in ids:
            if 0 <= tid <= 255:
                raw.append(tid)
            elif not skip_specials and tid in ID_TO_SPECIAL:
                raw.extend(ID_TO_SPECIAL[tid].encode("utf-8"))
        return bytes(raw).decode("utf-8", errors="replace")

    def to_metadata(self) -> dict[str, object]:
        return {
            "type": "utf8_byte_level",
            "vocab_size": self.vocab_size,
            "byte_range": [0, 255],
            "special_tokens": SPECIAL_TOKENS,
        }
