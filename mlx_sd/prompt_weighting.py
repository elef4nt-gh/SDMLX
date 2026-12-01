"""Prompt emphasis syntax for CLIP text encoding.

Implements the `(text:weight)` and `(text)` emphasis syntax that ComfyUI's own CLIPTextEncode
supports, so prompts written for standard ComfyUI behave the same way here. `[` and `]` are
left as ordinary characters, matching ComfyUI's own default parser.

Weighting is applied the same way ComfyUI's default ("comfy") parser does it: each weighted
token's *contextualized* output embedding is blended toward/away from its embedding in an
unweighted ("empty prompt") encoding, by the token's weight. This module only covers the
parsing/tokenization half of that (turning `text` into per-token ids + weights); the blend
itself happens where the CLIP model output is consumed.
"""

from typing import List, Tuple

_UPWEIGHT = 1.1

_ESCAPE_MAP = {
    "\\(": "\0LPAREN\0",
    "\\)": "\0RPAREN\0",
}
_UNESCAPE_MAP = {placeholder: literal[1:] for literal, placeholder in _ESCAPE_MAP.items()}


def _escape_literal_parens(text: str) -> str:
    for literal, placeholder in _ESCAPE_MAP.items():
        text = text.replace(literal, placeholder)
    return text


def _unescape_literal_parens(text: str) -> str:
    for placeholder, literal in _UNESCAPE_MAP.items():
        text = text.replace(placeholder, literal)
    return text


def _split_top_level_groups(text: str) -> List[str]:
    """Split into plain-text runs and well-nested `(...)` groups (kept whole, parens
    included). Unbalanced parens are left as plain text."""
    result = []
    current = ""
    depth = 0
    for ch in text:
        if ch == "(":
            if depth == 0 and current:
                result.append(current)
                current = ""
            current += ch
            depth += 1
        elif ch == ")":
            current += ch
            if depth > 0:
                depth -= 1
                if depth == 0:
                    result.append(current)
                    current = ""
        else:
            current += ch
    if current:
        result.append(current)
    return result


def _split_top_level_commas(text: str) -> List[str]:
    """Split on top-level commas, i.e. commas outside any nested `(...)` group."""
    segments = []
    current = ""
    depth = 0
    for ch in text:
        if ch == "(":
            depth += 1
            current += ch
        elif ch == ")":
            depth = max(depth - 1, 0)
            current += ch
        elif ch == "," and depth == 0:
            segments.append(current)
            current = ""
        else:
            current += ch
    segments.append(current)
    return segments


def _segment_explicit_weight(segment: str):
    """If `segment` is plain text ending in a bare `:weight` (not itself a nested
    `(...)` group), return `(text_without_weight, weight)`; otherwise `(segment, None)`."""
    trimmed = segment.strip()
    if len(trimmed) >= 2 and trimmed[0] == "(" and trimmed[-1] == ")":
        return segment, None  # nested group -- let recursion parse it as a whole
    colon = trimmed.rfind(":")
    if colon > 0:
        try:
            return trimmed[:colon], float(trimmed[colon + 1 :])
        except ValueError:
            pass
    return segment, None


def _token_weights(text: str, current_weight: float) -> List[Tuple[str, float]]:
    out: List[Tuple[str, float]] = []
    for item in _split_top_level_groups(text):
        is_group = len(item) >= 2 and item[0] == "(" and item[-1] == ")"
        if not is_group:
            out.append((item, current_weight))
            continue

        inner = item[1:-1]

        # A group holding a comma-separated list where every item carries its own
        # explicit `:weight` -- e.g. `(a:0.9, b:0.9, c:0.9)` -- is a list of
        # independently-weighted phrases, not one phrase ending in a single weight.
        # Require every segment to be explicit so this never fires on an ordinary
        # `(a, b, c:0.9)` grouped-upweight list, which keeps single-weight parity
        # with ComfyUI's own parser.
        segments = _split_top_level_commas(inner)
        parsed_segments = [_segment_explicit_weight(seg) for seg in segments]
        if len(segments) > 1 and all(w is not None for _text, w in parsed_segments):
            for idx, (seg_text, seg_weight) in enumerate(parsed_segments):
                out.extend(_token_weights(seg_text, seg_weight))
                if idx < len(parsed_segments) - 1:
                    out.append((", ", current_weight))
            continue

        weight = current_weight * _UPWEIGHT
        colon = inner.rfind(":")
        if colon > 0:
            candidate = inner[colon + 1 :]
            try:
                weight = float(candidate)
                inner = inner[:colon]
            except ValueError:
                pass
        out.extend(_token_weights(inner, weight))
    return out


def parse_prompt_weights(text: str) -> List[Tuple[str, float]]:
    """Parse emphasis syntax into a list of (chunk_text, weight) pairs, in order."""
    escaped = _escape_literal_parens(text)
    pairs = _token_weights(escaped, 1.0)
    return [(_unescape_literal_parens(chunk), weight) for chunk, weight in pairs]


def _weighted_groups(tokenizer, text: str) -> List[Tuple[List[int], float]]:
    """Tokenize `text` (honoring emphasis syntax) into one token group per parsed weighted
    segment -- the unit ComfyUI's `SDTokenizer.tokenize_with_weights` calls a "word" and
    tries to keep inside a single 77-token window. No bos/eos/padding, no length limit."""
    groups: List[Tuple[List[int], float]] = []
    for chunk_text, weight in parse_prompt_weights(text):
        if not chunk_text:
            continue
        groups.append((tokenizer.encode(chunk_text, add_special_tokens=False), weight))
    return groups


def _flat_ids_and_weights(tokenizer, text: str) -> Tuple[List[int], List[float]]:
    """All token ids and per-token weights of `text`, flattened across groups."""
    ids: List[int] = []
    weights: List[float] = []
    for group_ids, weight in _weighted_groups(tokenizer, text):
        ids.extend(group_ids)
        weights.extend([weight] * len(group_ids))
    return ids, weights


def _special_ids(tokenizer, pad_token_id):
    bos = tokenizer.bos_token_id
    eos = tokenizer.eos_token_id
    if pad_token_id is None:
        pad_token_id = tokenizer.pad_token_id
    if pad_token_id is None:
        pad_token_id = eos
    return bos, eos, pad_token_id


def tokenize_with_weights(tokenizer, text: str, max_length: int = 77, pad_token_id=None) -> Tuple[List[int], List[float]]:
    """Tokenize `text` honoring emphasis syntax.

    Returns `(token_ids, weights)`, both of length `max_length`, laid out the same way a plain
    `tokenizer(text, padding="max_length", max_length=max_length, truncation=True)` call would
    (bos, ..., eos, pad, pad, ...) but with a per-token weight instead of an implicit 1.0.
    Unweighted text produces weight 1.0 for every real token, so plain prompts are unaffected.
    `pad_token_id` overrides the tokenizer's own pad id (SDXL CLIP-G pads with 0).

    Content beyond `max_length - 2` real tokens is silently truncated -- use
    `tokenize_with_weights_chunks` instead where long prompts must not lose content.
    """
    bos, eos, pad = _special_ids(tokenizer, pad_token_id)
    ids, weights = _flat_ids_and_weights(tokenizer, text)

    body_len = max(max_length - 2, 0)
    ids = ids[:body_len]
    weights = weights[:body_len]

    out_ids = [bos] + ids + [eos]
    out_weights = [1.0] + weights + [1.0]

    pad_count = max_length - len(out_ids)
    if pad_count > 0:
        out_ids.extend([pad] * pad_count)
        out_weights.extend([1.0] * pad_count)

    return out_ids, out_weights


def tokenize_with_weights_chunks(
    tokenizer,
    text: str,
    chunk_size: int = 75,
    pad_token_id=None,
    max_word_length: int = 8,
) -> List[Tuple[List[int], List[float]]]:
    """Tokenize `text` honoring emphasis syntax into as many `chunk_size + 2`-token windows
    (bos, ..., eos, pad...) as needed instead of truncating. CLIP's position embeddings are
    fixed at 77, so each window is encoded separately and the embeddings are concatenated.

    Window packing follows ComfyUI's `SDTokenizer.tokenize_with_weights` exactly: each parsed
    weighted segment is one group. A group that does not fit in the current window closes it
    (eos + padding) and moves whole to the next window, unless it has `max_word_length` or
    more tokens, in which case it fills the current window and continues in the next.
    `pad_token_id` overrides the tokenizer's pad id (Comfy's SDXL CLIP-G pads with 0, CLIP-L
    with the end token). An empty prompt returns one (bos, eos, pad...) window.
    """
    bos, eos, pad = _special_ids(tokenizer, pad_token_id)
    max_length = chunk_size + 2

    windows: List[Tuple[List[int], List[float]]] = []
    ids: List[int] = [bos]
    weights: List[float] = [1.0]

    def close_window():
        ids.append(eos)
        weights.append(1.0)
        pad_count = max_length - len(ids)
        ids.extend([pad] * pad_count)
        weights.extend([1.0] * pad_count)
        windows.append((list(ids), list(weights)))
        ids[:] = [bos]
        weights[:] = [1.0]

    for group_ids, weight in _weighted_groups(tokenizer, text):
        is_large = len(group_ids) >= max_word_length
        while group_ids:
            if len(group_ids) + len(ids) > max_length - 1:
                if is_large:
                    remaining = max_length - 1 - len(ids)
                    ids.extend(group_ids[:remaining])
                    weights.extend([weight] * len(group_ids[:remaining]))
                    group_ids = group_ids[remaining:]
                close_window()
            else:
                ids.extend(group_ids)
                weights.extend([weight] * len(group_ids))
                group_ids = []
    close_window()
    return windows
