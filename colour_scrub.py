"""Keep image prompts pure black ink on cream paper.

The one accent colour in a short is a renderer-side UI overlay, never part of the
artwork. Every prompt that leaves the pipeline passes through this module first:
``find_colour_terms`` reports what a model would paint, ``strip_colour_clauses``
removes the smallest clause that carries it, and ``is_clean`` says whether anything
remains.
"""

import re

# Single words banned outright. Matching is on word boundaries, so "reading" and
# "predetermined" are safe. "grey" is handled separately: it is only allowed inside
# the flat-wash phrases the style actually uses.
_BANNED_WORDS = (
    "red", "blue", "azure", "crimson", "scarlet", "golden", "gold", "yellow",
    "green", "purple", "pink", "orange", "violet", "cyan", "magenta", "brown",
    "amber", "navy", "indigo", "teal", "turquoise", "maroon", "beige", "tan",
    "silver", "bronze", "copper", "khaki", "olive", "lime", "aqua", "lavender",
    "peach", "coral",
)

# Multi-word phrases and spellings that are not single colour words but still name
# a colour the artwork must not carry.
_BANNED_PHRASES = (
    "spot-colour", "spot-color", "spot colour", "spot color",
    "night light", "cold blue", "warm amber",
)

# The paper tone is part of the style, not a colour request. A hex that names it is
# allowed; every other hex is a colour request.
_ALLOWED_HEX = "#F4F0E6"

# "grey" / "gray" is a colour word except inside the flat wash the style calls for.
_GREY_WORD = re.compile(r"\bgr[ae]y\b", re.IGNORECASE)
_GREY_WASH = re.compile(
    r"flat light[-\s]gr[ae]y(?:\s+(?:wash|area))?|light[-\s]gr[ae]y\s+wash",
    re.IGNORECASE,
)

_WORD_PATTERNS = tuple(
    (word, re.compile(rf"\b{re.escape(word)}\b", re.IGNORECASE))
    for word in _BANNED_WORDS
)
_PHRASE_PATTERNS = tuple(
    (phrase, re.compile(re.escape(phrase), re.IGNORECASE))
    for phrase in _BANNED_PHRASES
)
_HEX = re.compile(r"#[0-9A-Fa-f]{6}\b")


def find_colour_terms(text: str) -> list[str]:
    """The colour terms in ``text``, once each, in the order they first appear.

    The paper hex ``#F4F0E6`` is not a colour term, and neither is "grey" inside a
    flat light-grey wash or area. A colour word buried inside another word is not a
    colour word.
    """
    hits: list[tuple[int, str]] = []

    for word, pattern in _WORD_PATTERNS:
        match = pattern.search(text)
        if match:
            hits.append((match.start(), word))

    for phrase, pattern in _PHRASE_PATTERNS:
        match = pattern.search(text)
        if match:
            hits.append((match.start(), phrase))

    for match in _HEX.finditer(text):
        if match.group(0).upper() != _ALLOWED_HEX.upper():
            hits.append((match.start(), match.group(0)))

    masked = _GREY_WASH.sub(lambda m: " " * len(m.group(0)), text)
    match = _GREY_WORD.search(masked)
    if match:
        hits.append((match.start(), match.group(0).lower()))

    hits.sort(key=lambda item: item[0])
    seen: list[str] = []
    for _, term in hits:
        if term not in seen:
            seen.append(term)
    return seen


def is_clean(text: str) -> bool:
    """True when ``text`` names no colour the artwork would paint."""
    return not find_colour_terms(text)


def strip_colour_clauses(text: str) -> str:
    """Remove the smallest comma or semicolon clause that carries a colour term.

    Everything else is kept, including the flat light-grey wash and the paper hex.
    A prompt that is nothing but a colour term is not emptied: the term is dropped
    and a placeholder stays so a caller never sends a blank prompt.
    """
    if is_clean(text):
        return text

    clauses = re.split(r"([,;])", text)
    kept: list[str] = []
    for index in range(0, len(clauses), 2):
        clause = clauses[index]
        separator = clauses[index + 1] if index + 1 < len(clauses) else ""
        if is_clean(clause):
            kept.append(clause)
            if separator and index + 2 < len(clauses):
                kept.append(separator)

    result = "".join(kept)
    result = re.sub(r"\s{2,}", " ", result).strip(" ,;")

    # A clause split cannot help when the colour sits inside one long clause (a character
    # signature has no commas) or the whole text was one dirty clause and got dropped.
    # Drop the colour word + the word it modifies so the surviving identity — the girl,
    # the raincoat — stays intact instead of deleting the whole outfit.
    if not result or not is_clean(result):
        cleaned = result or text
        for term in find_colour_terms(cleaned):
            cleaned = re.sub(rf"\b{re.escape(term)}\s+\w+", " ", cleaned, flags=re.IGNORECASE)
            cleaned = re.sub(rf"\s{re.escape(term)}\s+", " ", cleaned, flags=re.IGNORECASE)
        result = re.sub(r"\s{2,}", " ", cleaned).strip()

    if result:
        return result
    return "black ink on warm cream paper"
