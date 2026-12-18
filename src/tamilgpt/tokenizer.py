"""Reversible UTF-8 byte tokenizer; no pretrained vocabulary."""

from dataclasses import dataclass


@dataclass(frozen=True)
class ByteTokenizer:
    pad: int = 256
    bos: int = 257
    eos: int = 258

    def encode(self, text: str) -> list[int]:
        return list(text.encode("utf-8"))

    def decode(self, ids: list[int]) -> str:
        return bytes(i for i in ids if 0 <= i < 256).decode("utf-8", errors="replace")

    def prompt(self, question: str) -> list[int]:
        return [self.bos] + self.encode(question + "\nAnswer: ")

    def metadata(self) -> dict:
        return dict(type="utf8-byte", pad=self.pad, bos=self.bos, eos=self.eos)
