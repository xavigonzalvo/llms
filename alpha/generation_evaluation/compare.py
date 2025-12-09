"""
Compare generated text outputs from multiple models.
One input should be designated as the reference (e.g., GPT-2).
"""
import json
import argparse
from pathlib import Path
from typing import List, Dict
import os

# Load environment variables from .env file if it exists
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass  # dotenv not installed, will use system environment variables


def load_generations(json_path: Path) -> Dict:
    """Load generations from JSON file."""
    with open(json_path, 'r') as f:
        return json.load(f)


def print_header(text: str, char: str = "=", width: int = 100):
    """Print formatted header."""
    print(f"\n{char * width}")
    print(text)
    print(f"{char * width}")


def print_metadata(data: Dict):
    """Print metadata for a model."""
    meta = data['metadata']
    print(f"Model: {meta['model_label']}")
    print(f"Checkpoint: {meta['checkpoint_path']}")
    print(f"Step: {meta['step']}")
    print(f"Temperature: {meta['temperature']} | Max Tokens: {meta['max_tokens']} | Seed: {meta['seed']}")
    print(f"Parameters: {meta['num_params']:,}")
    print(f"Generated: {meta['timestamp']}")


def evaluate_with_llm(prompt: str, reference_text: str, comparison_text: str,
                      model_label: str, api_provider: str = "anthropic") -> Dict:
    """Use Claude or GPT-4 to evaluate text quality.

    Args:
        prompt: The original prompt
        reference_text: Text from reference model (e.g., GPT-2)
        comparison_text: Text from model being evaluated
        model_label: Label for the comparison model
        api_provider: "anthropic" for Claude or "openai" for GPT-4

    Returns:
        Dict with rating, explanation, and scores for both reference and comparison
    """
    evaluation_prompt = f"""You are an expert evaluator of language model outputs. Evaluate the quality of two text completions.

PROMPT: {prompt}

REFERENCE OUTPUT (GPT-2):
{reference_text}

MODEL OUTPUT ({model_label}):
{comparison_text}

Evaluate BOTH outputs independently on these criteria:
1. **Coherence**: Does it flow logically and make sense?
2. **Fluency**: Is the grammar and language natural?
3. **Relevance**: Does it stay on topic and follow from the prompt?
4. **Quality**: Overall language quality

For each output and each criterion, provide:
- A score from 1-10 (where 10 is excellent)
- Brief explanation

Then provide an overall assessment: Is the model output better, worse, or similar to the reference?

Format your response as JSON:
{{
  "reference_scores": {{
    "coherence": {{"score": <1-10>, "explanation": "..."}},
    "fluency": {{"score": <1-10>, "explanation": "..."}},
    "relevance": {{"score": <1-10>, "explanation": "..."}},
    "quality": {{"score": <1-10>, "explanation": "..."}}
  }},
  "comparison_scores": {{
    "coherence": {{"score": <1-10>, "explanation": "..."}},
    "fluency": {{"score": <1-10>, "explanation": "..."}},
    "relevance": {{"score": <1-10>, "explanation": "..."}},
    "quality": {{"score": <1-10>, "explanation": "..."}}
  }},
  "overall": {{"comparison": "better|worse|similar", "explanation": "..."}}
}}"""

    try:
        if api_provider == "anthropic":
            import anthropic
            client = anthropic.Anthropic(api_key=os.environ.get("ANTHROPIC_API_KEY"))
            message = client.messages.create(
                model="claude-3-5-sonnet-20241022",
                max_tokens=1000,
                messages=[{"role": "user", "content": evaluation_prompt}]
            )
            response_text = message.content[0].text
        elif api_provider == "openai":
            import openai
            client = openai.OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))
            response = client.chat.completions.create(
                model="gpt-4o",
                messages=[{"role": "user", "content": evaluation_prompt}],
                temperature=0
            )
            response_text = response.choices[0].message.content
        else:
            raise ValueError(f"Unknown API provider: {api_provider}")

        # Parse JSON response
        # Extract JSON from markdown code blocks if present
        if "```json" in response_text:
            response_text = response_text.split("```json")[1].split("```")[0].strip()
        elif "```" in response_text:
            response_text = response_text.split("```")[1].split("```")[0].strip()

        evaluation = json.loads(response_text)
        return evaluation

    except Exception as e:
        print(f"Error during LLM evaluation: {e}")
        return None


def compare_generations(reference_path: Path, comparison_paths: List[Path],
                       use_llm_eval: bool = False, api_provider: str = "anthropic"):
    """Compare generations from multiple models against a reference."""

    # Load reference
    print_header("LOADING MODELS")
    print("\n[REFERENCE]")
    reference_data = load_generations(reference_path)
    print_metadata(reference_data)

    # Load comparison models
    comparison_data = []
    for i, path in enumerate(comparison_paths, 1):
        print(f"\n[MODEL {i}]")
        data = load_generations(path)
        print_metadata(data)
        comparison_data.append(data)

    # Verify all have the same prompts
    ref_prompts = [g['prompt'] for g in reference_data['generations']]

    for i, data in enumerate(comparison_data, 1):
        comp_prompts = [g['prompt'] for g in data['generations']]
        if comp_prompts != ref_prompts:
            print(f"\nWarning: Model {i} has different prompts than reference!")

    # Compare outputs prompt by prompt
    print_header("GENERATION COMPARISON", "=", 100)

    all_evaluations = []  # Store evaluations for summary

    for idx, ref_gen in enumerate(reference_data['generations']):
        prompt = ref_gen['prompt']

        print(f"\n{'━' * 100}")
        print(f"PROMPT {idx + 1}: {prompt}")
        print(f"{'━' * 100}")

        # Show reference
        print(f"\n[REFERENCE: {reference_data['metadata']['model_label']}]")
        print(ref_gen['generated_text'])

        # Show comparisons
        for i, data in enumerate(comparison_data, 1):
            comp_gen = data['generations'][idx]
            print(f"\n[MODEL {i}: {data['metadata']['model_label']}]")
            print(comp_gen['generated_text'])

            # LLM evaluation
            if use_llm_eval:
                print(f"\n  🤖 LLM Evaluation (using {api_provider})...")
                evaluation = evaluate_with_llm(
                    prompt=prompt,
                    reference_text=ref_gen['generated_text'],
                    comparison_text=comp_gen['generated_text'],
                    model_label=data['metadata']['model_label'],
                    api_provider=api_provider
                )

                if evaluation:
                    all_evaluations.append({
                        'model': data['metadata']['model_label'],
                        'prompt_idx': idx + 1,
                        'evaluation': evaluation
                    })

                    print(f"\n  📊 Scores (Reference vs {data['metadata']['model_label']}):")
                    print(f"    Coherence:  {evaluation['reference_scores']['coherence']['score']}/10 vs {evaluation['comparison_scores']['coherence']['score']}/10")
                    print(f"               Ref: {evaluation['reference_scores']['coherence']['explanation']}")
                    print(f"               Model: {evaluation['comparison_scores']['coherence']['explanation']}")
                    print(f"    Fluency:    {evaluation['reference_scores']['fluency']['score']}/10 vs {evaluation['comparison_scores']['fluency']['score']}/10")
                    print(f"               Ref: {evaluation['reference_scores']['fluency']['explanation']}")
                    print(f"               Model: {evaluation['comparison_scores']['fluency']['explanation']}")
                    print(f"    Relevance:  {evaluation['reference_scores']['relevance']['score']}/10 vs {evaluation['comparison_scores']['relevance']['score']}/10")
                    print(f"               Ref: {evaluation['reference_scores']['relevance']['explanation']}")
                    print(f"               Model: {evaluation['comparison_scores']['relevance']['explanation']}")
                    print(f"    Quality:    {evaluation['reference_scores']['quality']['score']}/10 vs {evaluation['comparison_scores']['quality']['score']}/10")
                    print(f"               Ref: {evaluation['reference_scores']['quality']['explanation']}")
                    print(f"               Model: {evaluation['comparison_scores']['quality']['explanation']}")
                    print(f"\n  🎯 Overall: {evaluation['overall']['comparison'].upper()}")
                    print(f"    {evaluation['overall']['explanation']}")

    print_header("COMPARISON COMPLETE", "=", 100)

    # Summary
    print("\nSummary:")
    print(f"  Reference: {reference_data['metadata']['model_label']} (step {reference_data['metadata']['step']})")
    for i, data in enumerate(comparison_data, 1):
        print(f"  Model {i}: {data['metadata']['model_label']} (step {data['metadata']['step']})")
    print(f"  Total prompts compared: {len(ref_prompts)}")

    # LLM evaluation summary
    if use_llm_eval and all_evaluations:
        print_header("LLM EVALUATION SUMMARY", "=", 100)

        # Calculate reference averages (same across all evaluations)
        if all_evaluations:
            ref_coherence = sum(e['evaluation']['reference_scores']['coherence']['score'] for e in all_evaluations) / len(all_evaluations)
            ref_fluency = sum(e['evaluation']['reference_scores']['fluency']['score'] for e in all_evaluations) / len(all_evaluations)
            ref_relevance = sum(e['evaluation']['reference_scores']['relevance']['score'] for e in all_evaluations) / len(all_evaluations)
            ref_quality = sum(e['evaluation']['reference_scores']['quality']['score'] for e in all_evaluations) / len(all_evaluations)

            print(f"\n{reference_data['metadata']['model_label']} (Reference):")
            print(f"  Average Coherence:  {ref_coherence:.1f}/10")
            print(f"  Average Fluency:    {ref_fluency:.1f}/10")
            print(f"  Average Relevance:  {ref_relevance:.1f}/10")
            print(f"  Average Quality:    {ref_quality:.1f}/10")
            print(f"  Overall Average:    {(ref_coherence + ref_fluency + ref_relevance + ref_quality) / 4:.1f}/10")

        for data in comparison_data:
            model_label = data['metadata']['model_label']
            model_evals = [e for e in all_evaluations if e['model'] == model_label]

            if model_evals:
                print(f"\n{model_label}:")
                avg_coherence = sum(e['evaluation']['comparison_scores']['coherence']['score'] for e in model_evals) / len(model_evals)
                avg_fluency = sum(e['evaluation']['comparison_scores']['fluency']['score'] for e in model_evals) / len(model_evals)
                avg_relevance = sum(e['evaluation']['comparison_scores']['relevance']['score'] for e in model_evals) / len(model_evals)
                avg_quality = sum(e['evaluation']['comparison_scores']['quality']['score'] for e in model_evals) / len(model_evals)

                print(f"  Average Coherence:  {avg_coherence:.1f}/10 (Δ {avg_coherence - ref_coherence:+.1f})")
                print(f"  Average Fluency:    {avg_fluency:.1f}/10 (Δ {avg_fluency - ref_fluency:+.1f})")
                print(f"  Average Relevance:  {avg_relevance:.1f}/10 (Δ {avg_relevance - ref_relevance:+.1f})")
                print(f"  Average Quality:    {avg_quality:.1f}/10 (Δ {avg_quality - ref_quality:+.1f})")
                overall_avg = (avg_coherence + avg_fluency + avg_relevance + avg_quality) / 4
                ref_overall = (ref_coherence + ref_fluency + ref_relevance + ref_quality) / 4
                print(f"  Overall Average:    {overall_avg:.1f}/10 (Δ {overall_avg - ref_overall:+.1f})")

                # Count comparisons
                better = sum(1 for e in model_evals if e['evaluation']['overall']['comparison'] == 'better')
                worse = sum(1 for e in model_evals if e['evaluation']['overall']['comparison'] == 'worse')
                similar = sum(1 for e in model_evals if e['evaluation']['overall']['comparison'] == 'similar')
                print(f"  vs Reference: {better} better, {similar} similar, {worse} worse")


def main():
    parser = argparse.ArgumentParser(
        description='Compare generated text outputs. One input is the reference (e.g., GPT-2).',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Compare one model against GPT-2 reference
  python compare.py --reference gpt2_outputs.json trained_outputs.json

  # Compare with LLM evaluation (Claude)
  python compare.py --reference gpt2_outputs.json trained_outputs.json --llm-eval

  # Use OpenAI instead of Claude
  python compare.py --reference gpt2_outputs.json trained_outputs.json --llm-eval --api openai

  # Compare multiple models against reference
  python compare.py --reference gpt2_outputs.json model1.json model2.json model3.json --llm-eval
        """
    )
    parser.add_argument('--reference', type=str, required=True,
                       help='Path to reference model JSON (e.g., GPT-2)')
    parser.add_argument('comparison_files', type=str, nargs='+',
                       help='Path(s) to comparison model JSON files')
    parser.add_argument('--llm-eval', action='store_true',
                       help='Use LLM (Claude/GPT-4) to evaluate quality')
    parser.add_argument('--api', type=str, choices=['anthropic', 'openai'], default='openai',
                       help='API provider for LLM evaluation (default: anthropic)')

    args = parser.parse_args()

    # Check for API keys if LLM eval is requested
    if args.llm_eval:
        if args.api == 'anthropic' and not os.environ.get('ANTHROPIC_API_KEY'):
            print("Error: ANTHROPIC_API_KEY environment variable not set")
            print("Set it with: export ANTHROPIC_API_KEY='your-key-here'")
            return
        elif args.api == 'openai' and not os.environ.get('OPENAI_API_KEY'):
            print("Error: OPENAI_API_KEY environment variable not set")
            print("Set it with: export OPENAI_API_KEY='your-key-here'")
            return

    # Validate files exist
    reference_path = Path(args.reference)
    if not reference_path.exists():
        print(f"Error: Reference file not found at {reference_path}")
        return

    comparison_paths = []
    for path_str in args.comparison_files:
        path = Path(path_str)
        if not path.exists():
            print(f"Error: Comparison file not found at {path}")
            return
        comparison_paths.append(path)

    # Run comparison
    compare_generations(reference_path, comparison_paths,
                       use_llm_eval=args.llm_eval,
                       api_provider=args.api)


if __name__ == "__main__":
    main()
