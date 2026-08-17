"""
Interactive chat tool for JAX-trained LLM.
Loads a checkpoint and allows interactive conversation with the model.
"""
import pickle
import argparse
from pathlib import Path
import jax
import jax.numpy as jnp

from lib import tokenizer
from lib import model
from lib import model_configs
from lib.data_utils_sft import ASSISTANT_MARK, USER_MARK, render_chat

# Role markers are not tokenizer specials (the GPT-2 encoding only knows
# '<|endoftext|>'), so allowing them here is a no-op kept for clarity: what
# matters is that the prompt string matches training byte for byte, which is
# why it is built by data_utils_sft.render_chat rather than formatted here.
SPECIAL_TOKENS = {USER_MARK, ASSISTANT_MARK, "<|endoftext|>"}


def load_checkpoint(checkpoint_path):
  """Load a training checkpoint.

  Returns params dict with both trainable params and buffers.
  """
  with open(checkpoint_path, 'rb') as f:
    checkpoint = pickle.load(f)

  # Check if this is a TrainState-based checkpoint
  params = checkpoint['params']

  # If params is just the trainable params (from TrainState),
  # we need to reconstruct the full params dict
  if 'buffers' not in params and 'params' in params:
    # Old format: params = {'params': {...}, 'buffers': {...}}
    full_params = params
  else:
    # New format: checkpoint['params'] is just trainable params from TrainState.params
    # We don't have buffers saved, so we'll need to regenerate them
    full_params = {'params': params, 'buffers': None}

  return checkpoint, full_params


def create_generator(model_instance, context_length, max_new_tokens, temperature):
  """Create a JIT-compiled generator function.

  Args:
    model_instance: The GPT model instance
    context_length: Maximum context length
    max_new_tokens: Number of tokens to generate
    temperature: Sampling temperature (lower = more deterministic)

  Returns:
    JIT-compiled generator function
  """
  return tokenizer.build_generator(
    model_instance,
    max_new_tokens=max_new_tokens,
    context_length=context_length,
    temperature=temperature
  )


def chat_loop(model_instance, params, gpt_tokenizer, config,
       temperature=0.7, top_k=50, max_tokens=100, use_instruction_format=False):
  """Interactive chat loop.

  Args:
    use_instruction_format: If True, format prompts with <|user|> and <|assistant|> tokens
                           for instruction-tuned models.
  """
  context_length = config['context_length']
  conversation_history = []  # Track conversation for context

  print("\n" + "="*60)
  print("JAX LLM Chat Tool")
  print("="*60)
  print(f"Model: {config.get('model_name', 'unknown')}")
  print(f"Context length: {context_length}")
  print(f"Temperature: {temperature}")
  print(f"Max tokens: {max_tokens}")
  print(f"Instruction format: {'Enabled' if use_instruction_format else 'Disabled'}")
  print("\nType your prompt and press Enter to generate text.")
  print("Commands:")
  print("  /temp <value>  - Set temperature (e.g., /temp 0.8)")
  print("  /tokens <value> - Set max tokens (e.g., /tokens 150)")
  print("  /clear         - Clear conversation history")
  print("  /quit or /exit - Exit the chat")
  print("="*60 + "\n")

  current_temp = temperature
  current_max_tokens = max_tokens

  # Create initial generator
  generator = create_generator(model_instance, context_length, current_max_tokens, current_temp)
  rng = jax.random.PRNGKey(42)

  while True:
    try:
      user_input = input("You: ").strip()

      if not user_input:
        continue

      # Handle commands
      if user_input.startswith('/'):
        parts = user_input.split()
        cmd = parts[0].lower()

        if cmd in ['/quit', '/exit']:
          print("\nGoodbye!")
          break
        elif cmd == '/clear':
          conversation_history.clear()
          print("Conversation history cleared")
          continue
        elif cmd == '/temp' and len(parts) == 2:
          try:
            current_temp = float(parts[1])
            # Recreate generator with new temperature
            generator = create_generator(model_instance, context_length, current_max_tokens, current_temp)
            print(f"Temperature set to {current_temp}")
          except ValueError:
            print("Invalid temperature value")
          continue
        elif cmd == '/tokens' and len(parts) == 2:
          try:
            current_max_tokens = int(parts[1])
            # Recreate generator with new max_tokens
            generator = create_generator(model_instance, context_length, current_max_tokens, current_temp)
            print(f"Max tokens set to {current_max_tokens}")
          except ValueError:
            print("Invalid max tokens value")
          continue
        else:
          print("Unknown command")
          continue

      # Generate response
      if use_instruction_format:
        # Build prompt with conversation history
        conversation_history.append({"role": "user", "content": user_input})

        # Built by the same function the training data goes through, so the
        # prompt ends in '<|assistant|>\n' exactly as it does during training.
        # Joining the parts here used to leave off that final newline, which
        # made every generation start one token out of distribution.
        prompt_text = render_chat(conversation_history)

        # Encode with special tokens allowed
        ids = gpt_tokenizer.encode(prompt_text, allowed_special=SPECIAL_TOKENS)
        token_ids = jnp.expand_dims(jnp.array(ids, dtype=jnp.int32), axis=0)
      else:
        # Standard format (no instruction tokens)
        ids = gpt_tokenizer.encode(user_input, allowed_special={"<|endoftext|>"})
        token_ids = jnp.expand_dims(jnp.array(ids, dtype=jnp.int32), axis=0)

      print("\nGenerating", end="", flush=True)
      rng, gen_rng = jax.random.split(rng)
      predicted_token_ids = generator(params['params'], params['buffers'], token_ids, gen_rng)

      generated_text = tokenizer.token_ids_to_text(gpt_tokenizer, predicted_token_ids)

      # Extract only the new response (after the prompt)
      if use_instruction_format:
        # Remove the prompt from the generated text
        prompt_text_decoded = tokenizer.token_ids_to_text(gpt_tokenizer, token_ids)
        if generated_text.startswith(prompt_text_decoded):
          response = generated_text[len(prompt_text_decoded):].strip()
        else:
          response = generated_text

        # Stop at next special token or end
        for stop_token in ["<|user|>", "<|assistant|>", "<|endoftext|>"]:
          if stop_token in response:
            response = response[:response.index(stop_token)].strip()
            break

        # Add to conversation history
        conversation_history.append({"role": "assistant", "content": response})

        # Trim history if it gets too long (keep last N exchanges)
        max_history_exchanges = 5
        if len(conversation_history) > max_history_exchanges * 2:
          conversation_history = conversation_history[-(max_history_exchanges * 2):]
      else:
        # For non-instruction format, also strip <|endoftext|> if present
        response = generated_text
        if "<|endoftext|>" in response:
          response = response[:response.index("<|endoftext|>")].strip()

      print("\r" + " " * 20 + "\r", end="")  # Clear "Generating..."
      print(f"Model: {response.replace(chr(10), ' ')}\n")

    except KeyboardInterrupt:
      print("\n\nGoodbye!")
      break
    except Exception as e:
      print(f"\nError: {e}")
      continue


def main():
  parser = argparse.ArgumentParser(description='Interactive chat with JAX-trained LLM')
  parser.add_argument('checkpoint', type=str,
           help='Path to checkpoint file (e.g., checkpoints/checkpoint_8000.pkl)')
  parser.add_argument('--model-name', type=str, default='gpt-124m-short-context',
           help='Model configuration name (default: gpt-124m-short-context)')
  parser.add_argument('--temperature', type=float, default=0.7,
           help='Sampling temperature (default: 0.7)')
  parser.add_argument('--max-tokens', type=int, default=100,
           help='Maximum tokens to generate (default: 100)')
  parser.add_argument('--instruction-format', action='store_true',
           help='Use instruction format with <|user|> and <|assistant|> tokens (for fine-tuned models)')
  args = parser.parse_args()

  # Check if checkpoint exists
  checkpoint_path = Path(args.checkpoint)
  if not checkpoint_path.exists():
    print(f"Error: Checkpoint not found at {checkpoint_path}")
    print("\nAvailable checkpoints:")
    checkpoint_dir = Path('./checkpoints')
    if checkpoint_dir.exists():
      checkpoints = sorted(checkpoint_dir.glob('checkpoint_*.pkl'))
      for cp in checkpoints:
        print(f"  {cp}")
    return

  print(f"\nLoading checkpoint from {checkpoint_path}...")
  checkpoint, params = load_checkpoint(checkpoint_path)
  step = checkpoint.get('step', 'unknown')

  print(f"Checkpoint loaded (step: {step})")

  # Get model config
  model_config = model_configs.get_config(args.model_name)

  # Initialize model
  print(f"Initializing {args.model_name}...")
  gpt_model = model.GPTModel(model_config)

  # If buffers are missing, regenerate them
  if params['buffers'] is None:
    print("Regenerating attention mask buffers...")
    rng = jax.random.PRNGKey(0)
    full_params = model.create_model_params(rng, gpt_model, model_config)
    # Replace trainable params with loaded ones, keep generated buffers
    params = {'params': params['params'], 'buffers': full_params['buffers']}

  # Get tokenizer
  gpt_tokenizer = tokenizer.get_tokenizer()

  # Count parameters
  num_params, size_mb = gpt_model.count_trainable_parameters(params)
  print(f"Model parameters: {num_params:,} ({size_mb:.2f} MB)")

  # Check JAX devices
  devices = jax.devices()
  print(f"JAX backend: {jax.default_backend()}")
  print(f"Devices: {devices}")

  # Start chat loop
  chat_loop(gpt_model, params, gpt_tokenizer, model_config,
       temperature=args.temperature,
       max_tokens=args.max_tokens,
       use_instruction_format=args.instruction_format)


if __name__ == "__main__":
  main()
