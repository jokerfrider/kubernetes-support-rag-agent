"""Deterministic text normalization for the first lexical retrieval baseline."""

from __future__ import annotations

import re
import unicodedata


SEGMENT_RE = re.compile(
    r"[\u3400-\u4dbf\u4e00-\u9fff]+|[A-Za-z0-9]+(?:[._-][A-Za-z0-9]+)*"
)
HAN_RE = re.compile(r"^[\u3400-\u4dbf\u4e00-\u9fff]+$")
CAMEL_RE = re.compile(r"[A-Z]+(?=[A-Z][a-z]|$)|[A-Z]?[a-z]+|\d+")


def tokenize(text: str) -> list[str]:
    """Tokenize Chinese as unigrams/bigrams and Latin text as normalized words."""

    normalized = unicodedata.normalize("NFKC", text)
    tokens: list[str] = []

    for segment in SEGMENT_RE.findall(normalized):
        if HAN_RE.fullmatch(segment):
            tokens.extend(f"han:{char}" for char in segment)
            tokens.extend(
                f"han:{segment[index:index + 2]}"
                for index in range(len(segment) - 1)
            )
            continue

        folded_segment = segment.casefold()
        tokens.append(f"word:{folded_segment}")
        parts = [part for part in re.split(r"[._-]+", segment) if part]
        for part in parts:
            folded_part = part.casefold()
            if folded_part != folded_segment:
                tokens.append(f"word:{folded_part}")
            camel_parts = CAMEL_RE.findall(part)
            if len(camel_parts) > 1:
                tokens.extend(
                    f"word:{item.casefold()}" for item in camel_parts
                )

    return tokens

