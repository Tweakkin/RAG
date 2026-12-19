from transformers import AutoTokenizer, AutoModelForCausalLM


MODEL_NAME = "Qwen/Qwen3-0.6B"


def load_model():
    """Load the pretrained Qwen model and its tokenizer."""
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForCausalLM.from_pretrained(MODEL_NAME)

    return tokenizer, model


def tokenize_prompt(tokenizer, prompt: str):
    """Convert a prompt into PyTorch tensors."""
    inputs = tokenizer(prompt, return_tensors="pt")

    return inputs


def generate_answer(model, inputs):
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