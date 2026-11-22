# Generation Evaluation

Tools for evaluating text generation quality by comparing model outputs.

## Overview

This folder contains scripts to:
1. Generate text sequences from checkpoints and save to JSON
2. Compare outputs from multiple models side-by-side

## Usage

### Step 1: Generate Outputs

Generate outputs from your trained checkpoint:

```bash
python generate.py ../checkpoints/checkpoints_gpt124m_ctx512_bf16/ \
  --output outputs/trained_step_101556.json \
  --model-label "trained" \
  --temperature 0.7 \
  --max-tokens 50
```

Generate outputs from GPT-2 reference:

```bash
python generate.py ../checkpoints/checkpoints_gpt2/gpt2_hf_converted.pkl \
  --output outputs/gpt2_reference.json \
  --model-label "gpt2" \
  --temperature 0.7 \
  --model-name gpt-124m \
  --max-tokens 50
```

**Options:**
- `--prompts`: Custom prompts (space-separated)
- `--prompts-file`: File with prompts (one per line)
- `--temperature`: Sampling temperature (default: 0.7)
- `--max-tokens`: Maximum tokens to generate (default: 50)
- `--seed`: Random seed for reproducibility (default: 42)
- `--model-label`: Human-readable label for the model

### Step 2: Compare Outputs

#### Basic Comparison (Visual Only)

Compare your trained model against GPT-2:

```bash
python compare.py \
  --reference outputs/gpt2.json \
  outputs/trained_step_101556.json
```

#### LLM-Based Evaluation (Recommended)

Use Claude or GPT-4 to automatically evaluate quality.

**Setup API Key (choose one method):**

Option 1: Create a `.env` file in this directory:
```bash
# .env file
ANTHROPIC_API_KEY=your-key-here
```

Option 2: Export as environment variable:
```bash
export ANTHROPIC_API_KEY='your-key-here'
```

**Run comparison:**
```bash
python compare.py \
  --reference outputs/gpt2_reference.json \
  outputs/trained_step_101556.json \
  --llm-eval
```

Using OpenAI instead of Claude:

```bash
export OPENAI_API_KEY='your-key-here'

python compare.py \
  --reference outputs/gpt2_reference.json \
  outputs/trained_step_101556.json \
  --llm-eval --api openai
```

The LLM will evaluate each output on:
- **Coherence**: Logical flow and consistency
- **Fluency**: Grammar and natural language
- **Relevance**: Staying on topic
- **Quality**: Overall language quality

And provide:
- Scores (1-10) for each criterion
- Detailed explanations
- Overall comparison (better/worse/similar to reference)
- Average scores across all prompts

#### Compare Multiple Checkpoints

```bash
python compare.py \
  --reference outputs/gpt2_reference.json \
  outputs/trained_step_50000.json \
  outputs/trained_step_75000.json \
  outputs/trained_step_101556.json \
  --llm-eval
```

### Using Custom Prompts

Create a prompts file (`prompts.txt`):
```
The future of artificial intelligence is
Once upon a time in a distant land
The most important discovery in science was
```

Generate with custom prompts:
```bash
python generate.py ../checkpoints/checkpoints_gpt124m_ctx512_bf16/ \
  --output outputs/trained_custom.json \
  --prompts-file prompts.txt \
  --model-label "trained"
```

## Output Format

Generated JSON files contain:
- **metadata**: Model info, parameters, generation settings
- **generations**: List of prompt/generated_text pairs

Example:
```json
{
  "metadata": {
    "checkpoint_path": "checkpoints_large/checkpoint_101556.pkl",
    "model_label": "trained",
    "step": 101556,
    "temperature": 0.7,
    "max_tokens": 50,
    "seed": 42
  },
  "generations": [
    {
      "prompt": "The future of artificial intelligence is",
      "generated_text": "The future of artificial intelligence is..."
    }
  ]
}
```

## Tips

1. **Use the same seed and temperature** for fair comparisons
2. **Generate reference outputs once** and reuse for multiple comparisons
3. **Save outputs with descriptive names** (e.g., `trained_step_101556.json`)
4. **Create a prompts file** for consistent evaluation across checkpoints
5. **Use LLM evaluation** for objective quality metrics beyond visual inspection
6. **Note**: LLM evaluation uses API calls and incurs costs (typically ~$0.01-0.05 per comparison depending on text length)
