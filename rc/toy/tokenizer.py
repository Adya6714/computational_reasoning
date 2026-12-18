"""Byte-level BPE tokenizer for the toy model (2,048-token vocabulary by default).

Ids 0..255 are raw bytes, then the special tokens, then learned merges in rank order. Text is first split
into chunks (words with an optional leading space, single digits, runs of punctuation, runs of
whitespace); merges never cross a chunk boundary, so every digit stays its own token. Any string
round-trips through ``encode`` and ``decode`` because every byte has an id.
"""
from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

SPECIALS = ("<pad>", "<bos>", "<eos>")
CHUNK = re.compile(r" ?[A-Za-z_]+| ?[0-9]| ?[^\sA-Za-z0-9_]+|\s+(?!\S)|\s+")
FORMAT = "rc-toy-byte-bpe-v1"


def _chunks(text: str) -> list[bytes]:
    return [m.group(0).encode("utf-8") for m in CHUNK.finditer(text)]


def _merge(word: tuple[int, ...], pair: tuple[int, int], new_id: int) -> tuple[int, ...]:
    out: list[int] = []
    i = 0
    while i < len(word):
        if i + 1 < len(word) and word[i] == pair[0] and word[i + 1] == pair[1]:
            out.append(new_id)
            i += 2
        else:
            out.append(word[i])
            i += 1
    return tuple(out)


class ByteBPE:
    """A trained byte-level BPE. Build with ``train`` or ``load``."""

    def __init__(self, merges: list[tuple[int, int]], vocab_size: int):
        self.merges = [tuple(m) for m in merges]
        self.vocab_size = vocab_size
        self.n_base = 256 + len(SPECIALS)
        if self.n_base + len(self.merges) > vocab_size:
            raise ValueError(f"{len(self.merges)} merges do not fit in vocab_size {vocab_size}")
        self.ranks = {pair: i for i, pair in enumerate(self.merges)}
        self.bytes_of: list[bytes] = [bytes([b]) for b in range(256)] + [s.encode() for s in SPECIALS]
        for a, b in self.merges:
            self.bytes_of.append(self.bytes_of[a] + self.bytes_of[b])
        self._cache: dict[bytes, list[int]] = {}

    @property
    def pad_id(self) -> int:
        return 256 + SPECIALS.index("<pad>")

    @property
    def bos_id(self) -> int:
        return 256 + SPECIALS.index("<bos>")

    @property
    def eos_id(self) -> int:
        return 256 + SPECIALS.index("<eos>")

    @property
    def n_tokens(self) -> int:
        """Number of ids actually in use (bytes, specials and merges); at most ``vocab_size``."""
        return self.n_base + len(self.merges)

    @classmethod
    def train(cls, texts: list[str], vocab_size: int = 2048, min_frequency: int = 2) -> ByteBPE:
        """Learn merges greedily by pair frequency until the vocabulary is full or no pair occurs
        ``min_frequency`` times. Ties go to the smallest pair of ids, so training is deterministic."""
        n_base = 256 + len(SPECIALS)
        if vocab_size < n_base:
            raise ValueError(f"vocab_size must be at least {n_base}")
        words: Counter[tuple[int, ...]] = Counter()
        for text in texts:
            for chunk in _chunks(text):
                words[tuple(chunk)] += 1
        merges: list[tuple[int, int]] = []
        while n_base + len(merges) < vocab_size:
            pairs: Counter[tuple[int, int]] = Counter()
            for word, freq in words.items():
                for pair in zip(word, word[1:]):
                    pairs[pair] += freq
            if not pairs:
                break
            best = min(pairs, key=lambda p: (-pairs[p], p))
            if pairs[best] < min_frequency:
                break
            new_id = n_base + len(merges)
            merges.append(best)
            merged: Counter[tuple[int, ...]] = Counter()
            for word, freq in words.items():
                merged[_merge(word, best, new_id) if len(word) > 1 else word] += freq
            words = merged
        return cls(merges, vocab_size)

    def _encode_chunk(self, chunk: bytes) -> list[int]:
        cached = self._cache.get(chunk)
        if cached is not None:
            return cached
        word = tuple(chunk)
        while len(word) > 1:
            pair = min(zip(word, word[1:]), key=lambda p: self.ranks.get(p, len(self.ranks)))
            rank = self.ranks.get(pair)
            if rank is None:
                break
            word = _merge(word, pair, self.n_base + rank)
        self._cache[chunk] = list(word)
        return list(word)

    def encode(self, text: str) -> list[int]:
        """Token ids for ``text``; special tokens are never produced from text."""
        ids: list[int] = []
        for chunk in _chunks(text):
            ids += self._encode_chunk(chunk)
        return ids

    def decode(self, ids: list[int], skip_special: bool = True) -> str:
        specials = {self.pad_id, self.bos_id, self.eos_id}
        data = b"".join(self.bytes_of[i] for i in ids if not (skip_special and i in specials))
        return data.decode("utf-8", errors="replace")

    def to_dict(self) -> dict:
        return {"format": FORMAT, "vocab_size": self.vocab_size, "specials": list(SPECIALS),
                "merges": [list(m) for m in self.merges]}

    def save(self, path: str | Path) -> Path:
        p = Path(path)
        p.write_text(json.dumps(self.to_dict(), separators=(",", ":")) + "\n", encoding="utf-8")
        return p

    @classmethod
    def load(cls, path: str | Path) -> ByteBPE:
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        if d.get("format") != FORMAT or tuple(d.get("specials", ())) != SPECIALS:
            raise ValueError(f"{path} is not a {FORMAT} tokenizer")
        return cls([tuple(m) for m in d["merges"]], int(d["vocab_size"]))
