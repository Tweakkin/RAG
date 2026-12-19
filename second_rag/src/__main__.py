"""Expose the subject's six commands with a graceful CLI error boundary."""

import sys

from main import (
    index, search, search_dataset, answer, answer_dataset, evaluate,
)


def run() -> None:
    """Dispatch Python Fire commands and report errors without a traceback."""
    try:
        import fire

        fire.Fire({
            "index": index,
            "search": search,
            "search_dataset": search_dataset,
            "answer": answer,
            "answer_dataset": answer_dataset,
            "evaluate": evaluate,
        })
    except (OSError, ValueError, TypeError, KeyError, IndexError,
            AttributeError, ImportError, RuntimeError, OverflowError,
            RecursionError) as error:
        print(f"Error: {error}", file=sys.stderr)
        raise SystemExit(1) from None
    except KeyboardInterrupt:
        print("Interrupted.", file=sys.stderr)
        raise SystemExit(130) from None


if __name__ == "__main__":
    run()
