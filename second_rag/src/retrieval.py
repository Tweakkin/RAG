import math

from .tokenizer import tokenize_question


# These common question words keep 20% of their normal score.
LOW_WEIGHT_WORDS = {
    "what", "which", "how", "is", "are",
    "a", "an", "the", "of", "in", "to",
}


def score_chunks(
    question: str,
    chunks_term_frequencies: list[dict[str, int]],
    inverse_document_frequencies: dict[str, float],
) -> list[float]:
    """Calculate a simple TF-IDF search score for each chunk.

    Args:
        question: The search question, before tokenization.
        chunks_term_frequencies: Per-chunk token counts from prepare_chunks.
        inverse_document_frequencies: IDF weights from prepare_chunks.

    Returns:
        One score per chunk, in the same order as the input chunks.
        An empty question gives zero scores; no chunks gives an empty list.
        Scores sum logarithmic chunk TF times IDF for unique query tokens.
        Common question words contribute 20% of their normal value.
    """
    # Expand question identifiers selectively to avoid noisy short parts.
    question_tokens = set(tokenize_question(question))

    # Score every chunk using only the words from the question.
    chunk_scores: list[float] = []
    for chunk_term_frequencies in chunks_term_frequencies:
        chunk_score = 0.0
        for question_token in question_tokens:
            # A missing word contributes zero to this chunk's score.
            raw_tf = chunk_term_frequencies.get(question_token, 0)
            word_idf = inverse_document_frequencies.get(question_token, 0.0)
            tf = 1 + math.log(raw_tf) if raw_tf > 0 else 0.0
            contribution = tf * word_idf

            # Reduce the influence of common question words.
            if question_token in LOW_WEIGHT_WORDS:
                contribution *= 0.2

            chunk_score += contribution
        chunk_scores.append(chunk_score)

    return chunk_scores


def get_top_chunks(
    chunks: list[dict[str, str | int]],
    scores: list[float],
    k: int = 5,
) -> list[dict[str, str | int]]:
    """Return up to k matching chunks, ranked by descending score."""
    if len(chunks) != len(scores):
        raise ValueError("Each chunk must have exactly one score.")

    if k <= 0:
        return []

    # Keep each positive score connected to its chunk's index.
    scored_indices: list[tuple[float, int]] = []

    for chunk_index in range(len(chunks)):
        score = scores[chunk_index]

        if score > 0:
            scored_indices.append((score, chunk_index))

    # Sort by score, highest first.
    scored_indices.sort(key=lambda item: item[0], reverse=True)

    # Use the saved indices to retrieve the best chunks.
    top_chunks: list[dict[str, str | int]] = []

    for score, chunk_index in scored_indices[:k]:
        top_chunks.append(chunks[chunk_index])

    return top_chunks


def retrieve(
    question: str,
    all_chunks: list[dict[str, str | int]],
    chunks_tf: list[dict[str, int]],
    idf: dict[str, float],
    k: int = 5,
) -> list[dict[str, str | int]]:
    """Score the chunks for a question and return the top matches."""
    scores = score_chunks(question, chunks_tf, idf)
    return get_top_chunks(all_chunks, scores, k=k)
