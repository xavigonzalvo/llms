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
END_MARK = "<|endoftext|>"
SPECIAL_TOKENS = {USER_MARK, ASSISTANT_MARK, END_MARK}

# Strings that end a response when they appear in it. An instruction-tuned
# model is trained to close its answer with the end-of-text token, and the
# generator stops there; the role markers are here for the case where it runs
# on into the next turn instead. A base model knows neither role marker, so it
# only stops at end-of-text.
INSTRUCTION_STOPS = (USER_MARK, ASSISTANT_MARK, END_MARK)
COMPLETION_STOPS = (END_MARK,)

# A pasted code snippet arrives as many lines, and read a line at a time each
# one is sent off as its own prompt -- so a block has to be delimited. A line
# opening with a fence starts one and the closing fence ends it, which is what
# a whole fenced block pasted at once looks like too.
PASTE_FENCE = "```"
PASTE_END = "/end"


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


def create_generator(model_instance, context_length, max_new_tokens,
                     temperature, top_k, eot_token):
  """Create a JIT-compiled generator function.

  Args:
    model_instance: The GPT model instance
    context_length: Maximum context length
    max_new_tokens: Maximum number of tokens to generate
    temperature: Sampling temperature (lower = more deterministic)
    top_k: Sample only from the k highest-scoring tokens, or None for the
      full vocabulary
    eot_token: End-of-text token id, which ends generation early

  Returns:
    JIT-compiled generator function
  """
  return tokenizer.build_generator(
    model_instance,
    max_new_tokens=max_new_tokens,
    context_length=context_length,
    temperature=temperature,
    top_k=top_k,
    # Both a base model (end of document) and an instruction-tuned one (end of
    # answer) are trained to emit this, so stopping on it is right for either.
    stop_token=eot_token
  )


def truncate_at_stop(text, stops):
  """Cut a response at the earliest stop string it contains.

  Earliest by position, not by the order the stop strings are listed: a
  response that runs past its end-of-text token and on into a '<|user|>' turn
  has to be cut at the first of the two, and checking the list in order cut it
  at whichever happened to be listed first.

  Args:
    text: Decoded response text
    stops: Stop strings to look for

  Returns:
    The text up to the earliest stop string, stripped
  """
  found = [i for i in (text.find(stop) for stop in stops) if i != -1]
  return (text[:min(found)] if found else text).strip()


def read_block(prompt, continuation="... "):
  """Read one prompt from the terminal, a fenced block counting as one prompt.

  A line that opens with '```' (or the '/paste' command) starts a multi-line
  block, which ends at the next '```' or '/end' line. Everything between the
  two is one prompt, so pasted code keeps its line breaks instead of being
  sent off a line at a time, and a line inside it that starts with '/' stays
  text rather than being read as a command.

  Args:
    prompt: Prompt shown for the first line
    continuation: Prompt shown for the lines inside a block

  Returns:
    The prompt text, without the fences

  Raises:
    EOFError: End of input on the first line
  """
  first = input(prompt)
  opener = first.strip()
  # A fence may carry a language tag ('```python'), which is not part of the
  # prompt, so the opening line is dropped either way.
  if not opener.startswith(PASTE_FENCE) and opener.lower() != '/paste':
    return opener

  lines = []
  while True:
    try:
      line = input(continuation)
    except EOFError:
      # Ctrl-D closes an unterminated block rather than losing what was typed.
      break
    if line.strip() == PASTE_FENCE or line.strip().lower() == PASTE_END:
      break
    lines.append(line)
  # Only the surrounding blank lines go; the indentation of the first line is
  # part of the snippet.
  return "\n".join(lines).strip("\n")


def fit_history(history, gpt_tokenizer, budget):
  """Drop the oldest exchanges until the rendered prompt fits in `budget`.

  Trimming by tokens rather than by a fixed number of exchanges, because it is
  the token count the model actually has room for. An over-long prompt is not
  refused by the generator's sliding window, it is silently windowed -- and
  the part that falls out is the front, so the prompt stops beginning with a
  '<|user|>' marker and no longer looks like anything seen in training.

  Args:
    history: Turns as {'role', 'content'}, alternating and ending on a user
      turn
    gpt_tokenizer: Tokenizer for measuring the rendered prompt
    budget: Maximum prompt length in tokens

  Returns:
    Tuple of (kept history, rendered prompt, token ids). The ids exceed the
    budget only when a single exchange does, which the caller has to reject.
  """
  while True:
    prompt = render_chat(history)
    ids = gpt_tokenizer.encode(prompt, allowed_special=SPECIAL_TOKENS)
    if len(ids) <= budget or len(history) <= 1:
      return history, prompt, ids
    # Two turns at a time, so what is left still starts on a user turn.
    history = history[2:]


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
  print(f"Top-k: {top_k if top_k else 'disabled (full vocabulary)'}")
  print(f"Max tokens: {max_tokens}")
  print(f"Instruction format: {'Enabled' if use_instruction_format else 'Disabled'}")
  print("\nType your prompt and press Enter to generate text.")
  print("For code or any multi-line prompt, open with ``` (or /paste), then")
  print("close with ``` (or /end) on a line of its own.")
  print("Commands:")
  print("  /paste         - Start a multi-line prompt, ended by /end or ```")
  print("  /file <path>   - Send the contents of a file as the prompt")
  print("  /temp <value>  - Set temperature (e.g., /temp 0.8)")
  print("  /topk <value>  - Set top-k, 0 for the full vocabulary (e.g., /topk 40)")
  print("  /tokens <value> - Set max tokens (e.g., /tokens 150)")
  print("  /clear         - Clear conversation history")
  print("  /quit or /exit - Exit the chat")
  print("="*60 + "\n")

  current_temp = temperature
  current_top_k = top_k
  current_max_tokens = max_tokens
  eot_token = gpt_tokenizer.eot_token
  stops = INSTRUCTION_STOPS if use_instruction_format else COMPLETION_STOPS

  def rebuild():
    """Rebuild the generator after a sampling setting changes."""
    return create_generator(model_instance, context_length,
                            current_max_tokens, current_temp, current_top_k,
                            eot_token)

  # Create initial generator
  generator = rebuild()
  rng = jax.random.PRNGKey(42)

  while True:
    try:
      user_input = read_block("You: ")

      if not user_input:
        continue

      # Handle commands. Only a single-line prompt can be one: a fenced block
      # is returned with its fences stripped, so its lines never reach here.
      if user_input.startswith('/') and '\n' not in user_input:
        parts = user_input.split()
        cmd = parts[0].lower()

        if cmd == '/file':
          # Reading the file beats pasting it: no terminal paste limits, no
          # fence to remember, and the bytes are exactly what is on disk.
          if len(parts) < 2:
            print("Usage: /file <path>")
            continue
          path = Path(user_input.split(maxsplit=1)[1].strip())
          try:
            user_input = path.read_text()
          except OSError as e:
            print(f"Could not read {path}: {e}")
            continue
          if not user_input.strip():
            print(f"{path} is empty")
            continue
          print(f"Loaded {path} ({len(user_input)} characters)")
          # Falls through to generation with the file as the prompt.
        elif cmd in ['/quit', '/exit']:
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
            generator = rebuild()
            print(f"Temperature set to {current_temp}")
          except ValueError:
            print("Invalid temperature value")
          continue
        elif cmd == '/topk' and len(parts) == 2:
          try:
            value = int(parts[1])
            if value < 0:
              raise ValueError(parts[1])
            current_top_k = value or None
            # Recreate generator with new top-k
            generator = rebuild()
            print(f"Top-k set to "
                  f"{current_top_k if current_top_k else 'disabled'}")
          except ValueError:
            print("Invalid top-k value")
          continue
        elif cmd == '/tokens' and len(parts) == 2:
          try:
            value = int(parts[1])
            if not 0 < value < context_length:
              print(f"Max tokens must be between 1 and {context_length - 1}, "
                    f"so a prompt still fits alongside the response")
              continue
            current_max_tokens = value
            # Recreate generator with new max_tokens
            generator = rebuild()
            print(f"Max tokens set to {current_max_tokens}")
          except ValueError:
            print("Invalid max tokens value")
          continue
        else:
          print("Unknown command")
          continue

      # The prompt and the response share the context window, so the prompt
      # gets what is left after reserving room for the response. Training
      # applies the same rule -- an SFT example whose prompt and response do
      # not both fit in max_length is dropped rather than windowed.
      budget = context_length - current_max_tokens

      # Generate response
      if use_instruction_format:
        # The user turn is only committed to the history once a response
        # comes back, so a failed generation cannot leave a dangling user
        # turn behind and make the next prompt two user turns in a row.
        turns = conversation_history + [{"role": "user", "content": user_input}]

        # Built by the same function the training data goes through, so the
        # prompt ends in '<|assistant|>\n' exactly as it does during training.
        # Joining the parts here used to leave off that final newline, which
        # made every generation start one token out of distribution.
        turns, _, ids = fit_history(turns, gpt_tokenizer, budget)
        if len(ids) > budget:
          print(f"\nThat message is {len(ids)} tokens and only {budget} fit "
                f"alongside a {current_max_tokens}-token response. Shorten "
                f"it, or lower /tokens.\n")
          continue
      else:
        # Standard format (no instruction tokens)
        ids = gpt_tokenizer.encode(user_input, allowed_special={END_MARK})
        if len(ids) > budget:
          # Keeping the tail is what the model would condition on anyway once
          # the generator's window slid, only here it is visible rather than
          # silent.
          print(f"\nPrompt truncated to its last {budget} tokens "
                f"(was {len(ids)}).")
          ids = ids[-budget:]

      token_ids = jnp.expand_dims(jnp.array(ids, dtype=jnp.int32), axis=0)

      print("\nGenerating", end="", flush=True)
      rng, gen_rng = jax.random.split(rng)
      predicted_token_ids = generator(params['params'], params['buffers'], token_ids, gen_rng)

      # Decode only the generated tail. Slicing the ids is exact, where
      # stripping the decoded prompt off the front of the decoded whole
      # depended on the two agreeing character for character.
      response = truncate_at_stop(
        tokenizer.token_ids_to_text(
          gpt_tokenizer, predicted_token_ids[:, len(ids):]),
        stops)

      if use_instruction_format:
        # Commit both turns, along with any trimming fit_history did.
        conversation_history = turns + [
          {"role": "assistant", "content": response}]

      print("\r" + " " * 20 + "\r", end="")  # Clear "Generating..."
      # Printed with its line breaks intact: a flattened response is unreadable
      # as soon as the model answers with code.
      print(f"Model: {response}\n")

    except (KeyboardInterrupt, EOFError):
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
  parser.add_argument('--top-k', type=int, default=50,
           help='Sample only from the k highest-scoring tokens; 0 samples '
                'from the full vocabulary (default: 50)')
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
      # Runs live one level down, in ./checkpoints/checkpoints_<name>/ -- a
      # glob of the container alone finds nothing and prints an empty list.
      checkpoints = sorted(checkpoint_dir.glob('checkpoint_*.pkl'))
      checkpoints += sorted(checkpoint_dir.glob('*/checkpoint_final.pkl'))
      for cp in checkpoints:
        print(f"  {cp}")
      if not checkpoints:
        print(f"  (none found under {checkpoint_dir})")
    return

  print(f"\nLoading checkpoint from {checkpoint_path}...")
  checkpoint, params = load_checkpoint(checkpoint_path)
  step = checkpoint.get('step', 'unknown')

  print(f"Checkpoint loaded (step: {step})")

  # Get model config
  model_config = model_configs.get_config(args.model_name)

  # The prompt and the response share the context window, so a response that
  # fills it on its own leaves no room for anything to condition on.
  if not 0 < args.max_tokens < model_config['context_length']:
    print(f"Error: --max-tokens must be between 1 and "
          f"{model_config['context_length'] - 1} for {args.model_name}, "
          f"whose context window is {model_config['context_length']} tokens.")
    return
  if args.top_k < 0:
    print("Error: --top-k must be 0 (full vocabulary) or positive.")
    return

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
       top_k=args.top_k or None,
       max_tokens=args.max_tokens,
       use_instruction_format=args.instruction_format)


if __name__ == "__main__":
  main()
