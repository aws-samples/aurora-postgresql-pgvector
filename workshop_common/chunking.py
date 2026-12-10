"""Split text into overlapping chunks for embedding."""


def _cut_point(text: str, start: int, size: int) -> int:
    """Return where the chunk starting at ``start`` ends, preferring natural breaks."""
    limit = start + size
    if limit >= len(text):
        return len(text)
    floor = start + size // 2
    paragraph = text.rfind("\n\n", floor, limit)
    if paragraph != -1:
        return paragraph
    space = max(text.rfind(" ", floor, limit), text.rfind("\n", floor, limit))
    return space if space != -1 else limit


def _next_start(text: str, end: int, overlap: int) -> int:
    """Return where the next chunk starts: ``overlap`` characters back, on a word start."""
    start = end - overlap
    if start <= 0 or text[start - 1].isspace() or text[start].isspace():
        return max(start, 0)
    for position in range(start, end):
        if text[position].isspace():
            return position + 1
    return start


def chunk_text(text: str, *, size: int = 1000, overlap: int = 150) -> list[str]:
    """Split ``text`` into chunks of at most ``size`` characters that share ``overlap``.

    A chunk ends at a paragraph break when one falls in the second half of its window, else
    at a space, else mid-word. The next chunk starts at a word start inside the overlap.

    Args:
        text: The text to split.
        size: Maximum characters per chunk.
        overlap: Characters each chunk repeats from the end of the previous one.

    Returns:
        The chunks in order; an empty list when ``text`` is blank.

    Raises:
        ValueError: If ``size`` is not positive or ``overlap`` is not in ``[0, size)``.
    """
    if size <= 0 or not 0 <= overlap < size:
        raise ValueError(
            f"size must be positive and overlap must satisfy 0 <= overlap < size; "
            f"got size={size}, overlap={overlap}"
        )
    text = text.strip()
    chunks = []
    start = 0
    while text:
        end = _cut_point(text, start, size)
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= len(text):
            break
        start = max(_next_start(text, end, overlap), start + 1)
    return chunks
