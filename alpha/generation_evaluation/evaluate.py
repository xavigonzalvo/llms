"""
Score generations on their own terms, with no reference model.

This is the trajectory counterpart to compare.py. compare.py answers "is A
better than B" by putting both texts in one judge prompt; every score it
produces is anchored on the reference text, and it needs a reference to run at
all. That is the wrong instrument for watching one model improve over training:
the question is not "how does step 2380 compare to GPT-2" but "how good is step
2380", asked identically at every step.

So each generation is judged alone, against a fixed rubric with explicit score
anchors, and the scores are aggregated per checkpoint and sorted by step.

  python generation_evaluation/evaluate.py outputs/bf16_sweep \\
      --output outputs/bf16_sweep/scores.json

  # a single file, or several
  python generation_evaluation/evaluate.py outputs/trained.json outputs/gpt2.json


What the columns mean
---------------------

Four judge scores, each 1-10, graded independently by an LLM. The full score
bands are in RUBRIC below; they are calibrated to what a ~124M model partway
through pretraining can produce, not to a frontier model. Without that
calibration every sample lands at 2-4 and the trajectory flattens.

  fluency      Grammar and word choice, sentence by sentence. Does it read as
               English? A language model fixes this first, so it is normally
               the highest column at every step.
  coherence    Does the passage hold together ACROSS sentences -- is a subject
               introduced in the first sentence still there in the third? This
               is the hard one, and normally the lowest column. The gap between
               it and fluency is roughly what the remaining training buys.
  relevance    Does it continue THIS prompt, or drift onto another topic within
               a few words?
  factuality   Are the claims sensible? Confident nonsense and invented
               entities score low. For fiction prompts this grades internal
               consistency instead, there being no external truth to check.

  mean         The average of the four. A single number to sort the trajectory
               by; the individual columns say more when they diverge.

Two further columns are computed locally from the text, with no API call, and
are deterministic -- run them twice and get the same number:

  distinct_1   Unique words / total words. 1.0 means nothing repeats.
  repetition_4 Fraction of 4-word sequences occurring more than once. ~0.00 for
               healthy text; it jumps the moment a model starts looping.

These two do NOT measure quality -- a fluent passage and an incoherent one can
score the same. They exist as a zero-variance check on the judge scores, which
have variance: if coherence drops while repetition_4 stays flat, the model did
not start looping, so the drop is a real regression or it is judge noise.
Caveat: distinct_1 falls with length as vocabulary saturates, so it only
compares across runs that used the same --max-tokens.

Absolute LLM scores are less stable than pairwise ones -- the same text scored
twice can land a point apart. Three things keep the trajectory readable:
the rubric anchors below, averaging across all prompts in a file, and
--repeats N, which scores each generation N times and reports the standard
deviation so you can tell a real gain from judge noise.
"""
import argparse
import hashlib
import json
import os
import statistics
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

# Load environment variables from .env file if it exists
try:
    from dotenv import load_dotenv
    load_dotenv(Path(__file__).parent / '.env')
    load_dotenv()
except ImportError:
    pass  # dotenv not installed, will use system environment variables

# Default judge models. The Anthropic default is deliberately the current
# model rather than a dated snapshot: compare.py pinned
# claude-3-5-sonnet-20241022, which has since been retired and now 404s.
DEFAULT_MODELS = {
    'anthropic': 'claude-opus-5',
    'openai': 'gpt-4o',
}

CRITERIA = ('fluency', 'coherence', 'relevance', 'factuality')

# Anchors are the whole game for absolute scoring. Without them a judge
# compares against its own idea of good writing, parks every small-model
# sample at 2-4, and the trajectory flattens into noise. The bands below are
# calibrated to what a small model can actually produce, and the prompt says
# so explicitly.
RUBRIC = """You are grading text produced by a small (~124M parameter) language
model that is partway through pretraining. Grade it against what is achievable
for a model of this class, NOT against a frontier model or a human writer. Use
the full 1-10 range: a mid-training small model should land in the middle, and
reserving 8+ for frontier-quality prose makes these grades useless.

Score each criterion independently on 1-10:

fluency -- grammar, syntax, and word choice.
  1-3: broken syntax, word salad, non-words.
  4-6: mostly grammatical sentences, with occasional agreement or tense errors.
  7-8: consistently grammatical and natural at the sentence level.
  9-10: fluent and stylistically controlled throughout.

coherence -- does the passage hold together across sentences?
  1-3: each sentence unrelated to the last; subjects appear and vanish.
  4-6: local continuity for a sentence or two, then it drifts to a new topic.
  7-8: a consistent subject and situation held across the whole passage.
  9-10: a clear through-line, with later sentences building on earlier ones.

relevance -- does it actually continue THIS prompt?
  1-3: ignores the prompt entirely, or changes register immediately.
  4-6: starts on-topic and wanders off.
  7-8: stays on the prompt's topic and register throughout.
  9-10: engages the specific premise of the prompt, not just its subject area.

factuality -- are the claims sensible?
  1-3: confident nonsense, contradictions, invented entities treated as known.
  4-6: broadly plausible with some invented or wrong specifics.
  7-8: nothing clearly false; invented detail is flagged as fiction or fits it.
  9-10: accurate where checkable.
  For fiction prompts, grade internal consistency instead of external truth.

Judge only the continuation. The prompt is shown for context and is not the
model's work."""

SCORE_SCHEMA = {
    'type': 'object',
    'properties': {
        **{
            name: {
                'type': 'object',
                'properties': {
                    'score': {'type': 'integer', 'minimum': 1, 'maximum': 10},
                    'reason': {'type': 'string'},
                },
                'required': ['score', 'reason'],
                'additionalProperties': False,
            }
            for name in CRITERIA
        },
    },
    'required': list(CRITERIA),
    'additionalProperties': False,
}


def continuation_of(generation):
    """Split a generation into (prompt, continuation).

    generate.py stores the full decoded sequence, which begins with the prompt.
    The judge is shown them separately so it grades only what the model wrote.

    Args:
        generation: A {"prompt", "generated_text"} dict

    Returns:
        Tuple of (prompt, continuation)
    """
    prompt = generation['prompt']
    text = generation['generated_text']
    if text.startswith(prompt):
        return prompt, text[len(prompt):].strip()
    return prompt, text.strip()


def local_metrics(text):
    """Deterministic, API-free text statistics.

    These are not quality measures -- a fluent passage and a repetitive one can
    share a distinct-1 score. They exist because degeneration into repetition is
    both the characteristic failure of an undertrained model and the thing an
    LLM judge scores least consistently, so it is worth measuring exactly.

    Args:
        text: The continuation to measure

    Returns:
        Dict of metric name to value, or None if the text is too short
    """
    words = text.split()
    if len(words) < 8:
        return None
    bigrams = list(zip(words, words[1:]))
    fourgrams = list(zip(words, words[1:], words[2:], words[3:]))
    return {
        # Fraction of tokens/bigrams that are unique. Falls as the model
        # starts looping.
        'distinct_1': len(set(words)) / len(words),
        'distinct_2': len(set(bigrams)) / len(bigrams),
        # Fraction of 4-grams that appear more than once -- near zero for
        # healthy text, climbing sharply once a model gets stuck.
        'repetition_4': 1 - len(set(fourgrams)) / len(fourgrams),
    }


def build_messages(prompt, continuation):
    """Build the judge conversation for one generation."""
    return [
        {'role': 'system', 'content': RUBRIC},
        {'role': 'user', 'content':
            f'PROMPT (not the model\'s work):\n{prompt}\n\n'
            f'CONTINUATION TO GRADE:\n{continuation}'},
    ]


def score_anthropic(client, model, prompt, continuation):
    """Score one generation with the Anthropic API."""
    messages = build_messages(prompt, continuation)
    response = client.messages.create(
        model=model,
        max_tokens=2000,
        system=messages[0]['content'],
        messages=messages[1:],
        # Structured outputs guarantee the response parses, which matters when
        # a sweep makes hundreds of calls and one malformed reply would
        # otherwise punch a hole in the trajectory.
        output_config={'format': {'type': 'json_schema', 'schema': SCORE_SCHEMA}},
    )
    text = next(b.text for b in response.content if b.type == 'text')
    return json.loads(text)


def score_openai(client, model, prompt, continuation):
    """Score one generation with the OpenAI API."""
    response = client.chat.completions.create(
        model=model,
        messages=build_messages(prompt, continuation),
        response_format={
            'type': 'json_schema',
            'json_schema': {
                'name': 'generation_scores',
                'schema': SCORE_SCHEMA,
                'strict': True,
            },
        },
    )
    return json.loads(response.choices[0].message.content)


def score_generation(api, client, model, generation, repeats):
    """Score one generation, repeated for a noise estimate.

    Args:
        api: "anthropic" or "openai"
        client: The API client
        model: Judge model ID
        generation: A {"prompt", "generated_text"} dict
        repeats: How many times to score it

    Returns:
        Dict with per-criterion score lists, local metrics, and any error
    """
    prompt, continuation = continuation_of(generation)
    scorer = score_anthropic if api == 'anthropic' else score_openai

    # Keep whatever succeeds. A failed repeat used to abandon the whole
    # generation, and one rate-limited call then wiped an entire checkpoint
    # off the trajectory -- losing far more than the one score that failed.
    runs, errors = [], []
    for _ in range(repeats):
        try:
            runs.append(scorer(client, model, prompt, continuation))
        except Exception as exc:
            errors.append(f'{type(exc).__name__}: {exc}')

    if not runs:
        return {'prompt': prompt, 'error': errors[0]}

    result = {
        'prompt': prompt,
        'scores': {name: [r[name]['score'] for r in runs] for name in CRITERIA},
        'reasons': {name: runs[0][name]['reason'] for name in CRITERIA},
        'metrics': local_metrics(continuation),
    }
    if errors:
        result['partial_errors'] = errors
    return result


def aggregate(results):
    """Average per-criterion scores and local metrics across a file's prompts.

    Args:
        results: List of per-generation result dicts

    Returns:
        Dict with mean scores, an overall mean, spread, and mean local metrics
    """
    scored = [r for r in results if 'scores' in r]
    if not scored:
        return None

    means = {}
    for name in CRITERIA:
        # Average within a generation first (across repeats), then across
        # generations, so a prompt scored 3 times doesn't outweigh one scored
        # once.
        means[name] = statistics.fmean(
            statistics.fmean(r['scores'][name]) for r in scored)

    # One overall value per prompt. This is the sample the checkpoint mean is
    # computed from, so its spread -- not the repeat spread below -- is what
    # sets the uncertainty on that mean.
    per_prompt = [
        statistics.fmean(statistics.fmean(r['scores'][name]) for name in CRITERIA)
        for r in scored
    ]
    overall = statistics.fmean(per_prompt)

    # Standard error of the checkpoint mean, across prompts. With n prompts it
    # shrinks as sqrt(n), which is why widening the prompt set buys far more
    # resolution than adding repeats.
    if len(per_prompt) > 1:
        prompt_sd = statistics.stdev(per_prompt)
        sem = prompt_sd / len(per_prompt) ** 0.5
    else:
        prompt_sd = sem = None

    # Spread across repeats of the same text. This is judge self-consistency
    # only -- a useful diagnostic, but it understates the uncertainty on a
    # checkpoint mean because it ignores how much prompts disagree.
    repeat_spreads = [
        statistics.stdev(r['scores'][name])
        for r in scored for name in CRITERIA if len(r['scores'][name]) > 1
    ]

    metric_sets = [r['metrics'] for r in scored if r['metrics']]
    metrics = {
        key: statistics.fmean(m[key] for m in metric_sets)
        for key in metric_sets[0]
    } if metric_sets else {}

    return {
        'scores': means,
        'overall': overall,
        'per_prompt': per_prompt,
        'prompt_sd': prompt_sd,
        'sem': sem,
        # Half-width of the 95% interval on the checkpoint mean.
        'ci95': 1.96 * sem if sem is not None else None,
        'judge_noise': statistics.fmean(repeat_spreads) if repeat_spreads else None,
        'metrics': metrics,
        'num_scored': len(scored),
        'num_failed': len(results) - len(scored),
        # Generations that lost some but not all of their repeats: still
        # scored, but on fewer samples than the rest.
        'num_partial': sum(1 for r in scored if 'partial_errors' in r),
    }


def evaluation_fingerprint(data, api, model, repeats):
    """Identify an evaluation by what was judged and who judged it.

    --skip-existing keys on this rather than on the filename, because a
    filename is not evidence that the cached scores still apply. Regenerating
    a checkpoint at a different temperature or seed produces different text
    under the same name, and a score from gpt-4o is not interchangeable with
    one from Claude. Either change moves the fingerprint, so the entry is
    re-judged instead of silently carried forward.

    Args:
        data: The loaded generation file
        api: Judge provider
        model: Judge model ID
        repeats: Repeats per generation

    Returns:
        Hex digest identifying this (generations, judge) pair
    """
    payload = {
        'generations': data['generations'],
        'judge': {'api': api, 'model': model, 'repeats': repeats},
    }
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True).encode()).hexdigest()


def load_prior_evaluations(output_path):
    """Index a previous --output file by fingerprint, for --skip-existing.

    Entries whose judging failed are deliberately not indexed: a checkpoint
    lost to a rate limit should be retried on the next run, not cached as a
    permanent hole in the trajectory.

    Args:
        output_path: Path to a previous --output file, or None

    Returns:
        Dict of fingerprint to prior checkpoint entry
    """
    if not output_path or not Path(output_path).exists():
        return {}
    try:
        with open(output_path) as f:
            prior = json.load(f)
    except (json.JSONDecodeError, OSError) as exc:
        print(f'Warning: could not read {output_path} ({exc}); judging everything')
        return {}
    return {
        entry['fingerprint']: entry
        for entry in prior.get('checkpoints', [])
        if entry.get('fingerprint') and entry.get('summary')
    }


def load_inputs(paths):
    """Expand file and directory arguments into a list of generation files."""
    files = []
    for raw in paths:
        path = Path(raw)
        if path.is_dir():
            files.extend(sorted(path.glob('*.json')))
        elif path.is_file():
            files.append(path)
        else:
            print(f'Warning: {path} not found, skipping')
    return files


def sort_key(entry):
    """Order checkpoints by training step, with non-numeric steps last."""
    step = entry['metadata'].get('step')
    return (0, step) if isinstance(step, int) else (1, 0)


def main():
    parser = argparse.ArgumentParser(
        description='Score generations independently against a fixed rubric, '
                    'with no reference model. Use compare.py for head-to-head.',
        formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('inputs', nargs='+',
                        help='Generation JSON files, or a directory of them')
    parser.add_argument('--api', choices=['anthropic', 'openai'], default=None,
                        help='Judge provider (default: whichever has a key set)')
    parser.add_argument('--model', default=None,
                        help=f'Judge model (defaults: {DEFAULT_MODELS})')
    parser.add_argument('--repeats', type=int, default=1,
                        help='Score each generation N times and report the '
                             'spread, to separate real gains from judge noise '
                             '(default: 1)')
    parser.add_argument('--concurrency', type=int, default=4,
                        help='Parallel judge calls (default: 4). Lower this if '
                             'you keep hitting a per-minute token limit.')
    parser.add_argument('--max-retries', type=int, default=8,
                        help='SDK retries per call, which is how rate limits '
                             'are absorbed (default: 8)')
    parser.add_argument('--output', default=None,
                        help='Write the full scores to this JSON file')
    parser.add_argument('--skip-existing', action='store_true',
                        help='Reuse scores already in --output instead of '
                             're-judging, so a sweep can be re-run as training '
                             'produces more checkpoints. Entries are re-judged '
                             'anyway if their generations or the judge model '
                             'changed, or if they failed last time.')
    args = parser.parse_args()

    files = load_inputs(args.inputs)
    if not files:
        print('Error: no generation files found')
        return 1

    # --output is the cache, so without it there is nothing to skip against
    # and nowhere to record this run for the next one.
    if args.skip_existing and not args.output:
        print('Error: --skip-existing needs --output; that file is both where '
              'prior scores are read from and where this run is saved.')
        return 1

    # Provider selection: explicit flag wins, else whichever key is present.
    api = args.api
    if api is None:
        if os.environ.get('ANTHROPIC_API_KEY'):
            api = 'anthropic'
        elif os.environ.get('OPENAI_API_KEY'):
            api = 'openai'
        else:
            print('Error: set ANTHROPIC_API_KEY or OPENAI_API_KEY '
                  '(a .env in this folder is picked up)')
            return 1

    key = os.environ.get('ANTHROPIC_API_KEY' if api == 'anthropic'
                         else 'OPENAI_API_KEY')
    if not key:
        print(f'Error: --api {api} needs '
              f'{"ANTHROPIC_API_KEY" if api == "anthropic" else "OPENAI_API_KEY"}')
        return 1

    model = args.model or DEFAULT_MODELS[api]
    # A sweep is a burst of identical-sized calls, which is exactly the shape
    # that trips a per-minute token limit. Both SDKs honour the server's
    # retry-after on a 429, so the fix is to let them retry for longer than
    # the default 2 attempts rather than to hand-roll backoff.
    try:
        if api == 'anthropic':
            import anthropic
            client = anthropic.Anthropic(api_key=key, max_retries=args.max_retries)
        else:
            import openai
            client = openai.OpenAI(api_key=key, max_retries=args.max_retries)
    except ImportError:
        print(f'Error: the {api} package is not installed in this environment. '
              f'Run: pip install {api}')
        return 1

    # Load first so a malformed file fails before any spend. Anything that is
    # not a generation file is skipped rather than fatal: the natural place to
    # put --output is beside the generations it scores, so a directory
    # argument routinely globs up this tool's own scores.json.
    output_path = Path(args.output).resolve() if args.output else None
    loaded = []
    for path in files:
        if output_path and path.resolve() == output_path:
            continue
        try:
            with open(path) as f:
                data = json.load(f)
        except json.JSONDecodeError as exc:
            print(f'Warning: {path} is not valid JSON ({exc}); skipping')
            continue
        if not isinstance(data, dict) or 'generations' not in data:
            print(f'Warning: {path} is not a generate.py output; skipping')
            continue
        data.setdefault('metadata', {})
        loaded.append((path, data))

    if not loaded:
        print('Error: none of the inputs are generate.py output files')
        return 1
    loaded.sort(key=lambda pair: sort_key(pair[1]))

    prior = load_prior_evaluations(args.output) if args.skip_existing else {}
    fingerprints = [evaluation_fingerprint(d, api, model, args.repeats)
                    for _, d in loaded]
    to_judge = [i for i, fp in enumerate(fingerprints) if fp not in prior]

    total_calls = sum(len(loaded[i][1]['generations']) for i in to_judge) * args.repeats
    if prior:
        print(f'Reusing {len(loaded) - len(to_judge)} evaluations from '
              f'{args.output}')
    print(f'Judging {len(to_judge)} files with {model} ({api}), '
          f'{total_calls} calls at concurrency {args.concurrency}\n')

    report = []
    for index, (path, data) in enumerate(loaded):
        meta = data['metadata']
        label = meta.get('model_label', path.stem)

        cached = prior.get(fingerprints[index])
        if cached is not None:
            # Re-aggregate from the cached per-generation scores rather than
            # trusting the stored summary. The raw judgements are what cost
            # money; the statistics over them are free, so a summary written
            # by an older version of this file gets the current ones without
            # re-judging anything.
            cached = dict(cached, summary=aggregate(cached['generations']))
            print(f'  {label}: {cached["summary"]["overall"]:.2f}/10  (reused)')
            report.append(cached)
            continue

        with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
            results = list(pool.map(
                lambda g: score_generation(api, client, model, g, args.repeats),
                data['generations']))

        summary = aggregate(results)
        report.append({
            'file': str(path),
            'label': label,
            'step': meta.get('step'),
            'fingerprint': fingerprints[index],
            'summary': summary,
            'generations': results,
        })

        if summary is None:
            first = next((r['error'] for r in results if 'error' in r), 'unknown')
            print(f'  {label}: all judgements '
                  f'failed -- {first}')
        else:
            notes = []
            if summary['num_failed']:
                notes.append(f'{summary["num_failed"]} unscored')
            if summary['num_partial']:
                notes.append(f'{summary["num_partial"]} on fewer repeats')
            print(f'  {label}: '
                  f'{summary["overall"]:.2f}/10'
                  + (f'  ({", ".join(notes)})' if notes else ''))

    # Trajectory table
    graded = [e for e in report if e['summary']]
    if graded:
        print()
        header = (f'{"step":>8}  ' + '  '.join(f'{c[:5]:>5}' for c in CRITERIA)
                  + f'  {"mean":>5} {"+/-95%":>7}  {"dist1":>5}  {"rep4":>5}')
        print(header)
        print('-' * len(header))
        for entry in graded:
            s = entry['summary']
            m = s['metrics']
            step = entry['step'] if entry['step'] is not None else '-'
            ci = f'{s["ci95"]:7.2f}' if s['ci95'] is not None else f'{"n/a":>7}'
            print(f'{str(step):>8}  '
                  + '  '.join(f'{s["scores"][c]:5.2f}' for c in CRITERIA)
                  + f'  {s["overall"]:5.2f} {ci}'
                  + f'  {m.get("distinct_1", float("nan")):5.2f}'
                  + f'  {m.get("repetition_4", float("nan")):5.2f}')

        n_prompts = graded[0]['summary']['num_scored']
        print(f'\n+/-95% is the half-width of the 95% interval on the mean, from '
              f'the spread across\n{n_prompts} prompts. Two checkpoints differ '
              f'only if the gap exceeds their combined interval:')

        # Adjacent-step comparisons. Sorted order is the training trajectory,
        # so this answers the question actually being asked -- did the model
        # get better between these two checkpoints -- rather than leaving the
        # reader to eyeball overlapping error bars.
        comparisons = [e for e in graded if e['summary']['ci95'] is not None]
        significant = 0
        for before, after in zip(comparisons, comparisons[1:]):
            lo, hi = before['summary'], after['summary']
            diff = hi['overall'] - lo['overall']
            # Combined uncertainty of a difference of two independent means.
            combined = (lo['sem'] ** 2 + hi['sem'] ** 2) ** 0.5 * 1.96
            is_sig = abs(diff) > combined
            significant += is_sig
            print(f'  {str(lo and before["step"]):>6} -> {str(after["step"]):<6}'
                  f'  {diff:+5.2f}  +/-{combined:4.2f}   '
                  + ('SIGNIFICANT' if is_sig else '-'))

        if comparisons and not significant:
            print('\nNo adjacent pair is distinguishable. The trajectory may '
                  'still be real -- compare\nthe first and last rows -- but '
                  'this prompt set cannot resolve step-to-step change.')
        if n_prompts < 20:
            print(f'\nUncertainty here is dominated by prompt-to-prompt spread, '
                  f'not judge noise, and\nshrinks as sqrt(prompts). With '
                  f'{n_prompts} prompts, more prompts buy far more resolution\n'
                  f'than more repeats: see --prompts-file on generate.py.')

        noise = [e['summary']['judge_noise'] for e in graded
                 if e['summary']['judge_noise'] is not None]
        if noise:
            print(f'\nJudge self-consistency (SD across {args.repeats} repeats of '
                  f'identical text): {statistics.fmean(noise):.2f}.')
            print('This is a diagnostic only -- it is not the uncertainty on '
                  'the mean above.')

    if args.output:
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, 'w') as f:
            json.dump({
                'judge': {'api': api, 'model': model, 'repeats': args.repeats},
                'rubric': RUBRIC,
                'checkpoints': report,
            }, f, indent=2)
        print(f'\nScores written to {output_path}')

    return 0


if __name__ == '__main__':
    sys.exit(main())
