from typing import Any


MODEL_NAME = "Qwen/Qwen3-0.6B"


def load_model(model_name: str = MODEL_NAME) -> tuple[Any, Any]:
    """Load the pretrained Qwen model and its tokenizer."""
    from transformers import AutoTokenizer, AutoModelForCausalLM

    tokenizer = AutoTokenizer.from_pretrained(
        model_name, cache_dir=".cache/models"
    )
    model = AutoModelForCausalLM.from_pretrained(
        model_name, cache_dir=".cache/models"
    )

    return tokenizer, model


def tokenize_prompt(tokenizer: Any, prompt: str) -> Any:
    """Convert a Qwen chat prompt into PyTorch tensors."""
    prompt = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}],
        tokenize=False, add_generation_prompt=True, enable_thinking=False,
    )
    inputs = tokenizer(prompt, return_tensors="pt", add_special_tokens=False)

    return inputs


def generate_answer(model: Any, inputs: Any) -> Any:
    """Generate an answer and return only the newly generated token IDs."""

    # Generate up to 200 new tokens
    outputs = model.generate(
        input_ids=inputs["input_ids"],
        attention_mask=inputs["attention_mask"],
        max_new_tokens=200
    )

    # Get the number of tokens in the original prompt
    input_length = inputs["input_ids"].shape[1]

    # Keep only the newly generated tokens
    generated_ids = outputs[0][input_length:]

    return generated_ids
