import re


# Takes a chunk's text and returns a list of tokens
def tokenize(text: str) -> list[str]:
    """Keep complete identifiers and add their individual words."""

    # Keep letters, numbers, and underscores.
    # Preserve capitals so we can detect word boundaries.
    cleaned = ""
    for character in text:
        if character.isalnum() or character == "_":
            cleaned += character
        else:
            cleaned += " "

    # Store the resulting tokens.
    tokens: list[str] = []

    # Process each word separately.
    for word in cleaned.split():

        # Skip words containing only underscores.
        if not word.strip("_"):
            continue

        # Keep the complete identifier in lowercase.
        tokens.append(word.lower())

        # Separate an acronym from the next word.
        # "HTTPServer" -> "HTTP Server"
        separated = re.sub(
            r"([A-Z]+)([A-Z][a-z])",
            r"\1 \2",
            word,
        )

        # Separate lowercase letters or digits from a following capital.
        # "BatchedExperts" -> "Batched Experts"
        separated = re.sub(
            r"([a-z0-9])([A-Z])",
            r"\1 \2",
            separated,
        )

        # Split underscores too, then lowercase all parts.
        parts = separated.replace("_", " ").lower().split()

        # Add the parts without duplicating an unchanged word.
        if parts != [word.lower()]:
            tokens.extend(parts)

    return tokens

def tokenize_question(text: str) -> list[str]:
    """Keep original words and selectively add identifier parts."""

    # Remove punctuation while preserving capitals and underscores.
    cleaned = ""
    for character in text:
        if character.isalnum() or character == "_":
            cleaned += character
        else:
            cleaned += " "

    tokens: list[str] = []

    for word in cleaned.split():
        # Ignore words containing only underscores.
        if not word.strip("_"):
            continue

        # Always keep the complete word.
        base_tokens = [word.lower()]

        # Keep the old underscore-splitting behavior.
        if "_" in word:
            for part in word.lower().split("_"):
                if part:
                    base_tokens.append(part)

        tokens.extend(base_tokens)

        # Get extra parts from the existing regex tokenizer.
        extra_parts = [
            part for part in tokenize(word)
            if part not in base_tokens
        ]

        # Add them only if EVERY extra part has at least 3 characters.
        if extra_parts and all(len(part) >= 3 for part in extra_parts):
            tokens.extend(extra_parts)

    return tokens
