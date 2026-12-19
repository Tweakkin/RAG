import math

from .tokenizer import tokenize


# Receive tokens, return their counts.
def term_frequency(tokens: list[str]) -> dict[str, int]:
    """Count how often each token occurs in one chunk."""
    counts: dict[str, int] = {}

    for token in tokens:
        if token in counts:
            counts[token] += 1
        else:
            counts[token] = 1

    return counts


# How many chunks contain each token
def document_frequency(chunks_tokens: list[list[str]]) -> dict[str, int]:
    """Count how many chunks contain each token, once per chunk."""
    counts: dict[str, int] = {}  # Store how many chunks contain each token.

    for tokens in chunks_tokens:  # Visit each chunk's list of tokens.
        for token in set(tokens):  # Count a token only once per chunk.
            if token in counts:
                counts[token] += 1  # Another chunk contains this token.
            else:
                counts[token] = 1  # First chunk containing this token.

    return counts


# Returns each token and its weight
def inverse_document_frequency(
    df: dict[str, int],
    total_chunks: int
) -> dict[str, float]:
    """Calculate IDF weights from chunk document frequencies."""
    idf: dict[str, float] = {}

    for word, count in df.items():
        idf[word] = math.log(total_chunks / count) + 1
    return idf


def prepare_chunks(
    chunks_dict: list[dict[str, str | int]],
) -> tuple[list[dict[str, int]], dict[str, float]]:
    """Prepare corpus statistics once for reuse across search questions.

    Args:
        chunks_dict: Ordered chunks containing a string in the 'text' field.

    Returns:
        A tuple containing token counts for each chunk, in input order,
        and the collection-wide IDF weights.

    Raises:
        ValueError: If a chunk's text is not a string.
        KeyError: If a chunk has no 'text' field.
    """
    chunks_tokens: list[list[str]] = []
    for chunk in chunks_dict:
        chunk_text = chunk["text"]
        if not isinstance(chunk_text, str):
            raise ValueError("Each chunk's text must be a string.")
        chunks_tokens.append(tokenize(chunk_text))

    # Count each word's occurrences separately inside each chunk.
    chunks_term_frequencies: list[dict[str, int]] = []
    for chunk_tokens in chunks_tokens:
        chunks_term_frequencies.append(term_frequency(chunk_tokens))

    # Calculate collection-wide DF, then IDF weights.
    document_frequencies = document_frequency(chunks_tokens)
    total_chunks = len(chunks_dict)
    inverse_document_frequencies = inverse_document_frequency(
        document_frequencies, total_chunks
    )
    return chunks_term_frequencies, inverse_document_frequencies
