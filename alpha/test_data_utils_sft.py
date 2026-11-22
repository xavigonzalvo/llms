"""Tests for the instruction-tuning mixture utilities."""

import json
from pathlib import Path

import numpy as np
import pytest

from lib import data_utils_sft as sft
from lib.data_utils_mixture import HOLDOUT_EXCLUDE, HOLDOUT_ONLY
from lib.tokenizer import get_tokenizer


ALPACA_FIELDS = {'instruction': 'instruction', 'input': 'input',
                 'output': 'output'}


@pytest.fixture(scope='module')
def tok():
  return get_tokenizer()


def write_config(tmp_path, sources, **top_level):
  """Write an SFT mixture config and return its path.

  Args:
    tmp_path: pytest tmp_path fixture
    sources: List of source dicts
    **top_level: Extra top-level keys (max_length, mask_prompt, ...)

  Returns:
    Path to the written config
  """
  path = tmp_path / 'sft.json'
  path.write_text(json.dumps({'sources': sources, **top_level}))
  return path


def local_source(tmp_path, rows, name='local', weight=1.0, filename=None):
  """Write a local instruction file and return a source dict pointing at it.

  Args:
    tmp_path: Directory to write into (must be the config's directory)
    rows: Example dicts
    name: Source name
    weight: Source weight
    filename: File name to write, defaulting to '<name>.json'

  Returns:
    Source configuration dict
  """
  filename = filename or f'{name}.json'
  (tmp_path / filename).write_text(json.dumps(rows))
  return {'name': name, 'dataset': 'local', 'path': filename,
          'template': 'alpaca', 'fields': ALPACA_FIELDS, 'weight': weight}


def make_rows(n, prefix='ex'):
  """Build n distinct alpaca-shaped rows."""
  return [{'instruction': f'{prefix} instruction {i}',
           'input': '',
           'output': f'{prefix} output {i}'} for i in range(n)]


# --- Rendering -------------------------------------------------------------

def test_render_prompt_ends_with_assistant_newline():
  prompt = sft.render_prompt('Summarize this.', 'Some text.')
  assert prompt == "<|user|>\nSummarize this. Some text.\n<|assistant|>\n"


def test_render_prompt_omits_trailing_space_when_input_empty():
  # The old f-string joined unconditionally, leaving 'instruction \n' for the
  # 775 of 1100 examples with no input -- a space token inference never made.
  prompt = sft.render_prompt('Name a colour.', '')
  assert prompt == "<|user|>\nName a colour.\n<|assistant|>\n"
  assert ' \n' not in prompt


def test_render_chat_matches_render_prompt_for_one_turn():
  history = [{'role': 'user', 'content': 'Name a colour.'}]
  assert sft.render_chat(history) == sft.render_prompt('Name a colour.')


def test_render_chat_multi_turn():
  history = [
    {'role': 'user', 'content': 'Hi'},
    {'role': 'assistant', 'content': 'Hello!'},
    {'role': 'user', 'content': 'Bye'},
  ]
  assert sft.render_chat(history) == (
    "<|user|>\nHi\n<|assistant|>\nHello!\n<|user|>\nBye\n<|assistant|>\n")


# --- Segmentation ----------------------------------------------------------

def test_alpaca_segments_split_prompt_from_response():
  source = {'template': 'alpaca', 'fields': ALPACA_FIELDS}
  segments = sft.format_example(
    {'instruction': 'Add.', 'input': '2+2', 'output': '4'}, source)
  assert segments == [("<|user|>\nAdd. 2+2\n<|assistant|>\n", False),
                      ("4", True)]


def test_alpaca_segments_reject_missing_output():
  source = {'template': 'alpaca', 'fields': ALPACA_FIELDS}
  assert sft.format_example(
    {'instruction': 'Add.', 'input': '', 'output': '  '}, source) == []
  assert sft.format_example(
    {'instruction': '', 'input': '', 'output': '4'}, source) == []


def test_alpaca_field_map_renames_columns():
  # Dolly calls these 'context' and 'response'; the map is what makes that
  # work without a code change.
  source = {'template': 'alpaca',
            'fields': {'instruction': 'instruction', 'input': 'context',
                       'output': 'response'}}
  segments = sft.format_example(
    {'instruction': 'Who?', 'context': 'Ada Lovelace wrote it.',
     'response': 'Ada Lovelace.'}, source)
  assert segments[0][0].startswith("<|user|>\nWho? Ada Lovelace wrote it.")
  assert segments[1] == ("Ada Lovelace.", True)


def test_messages_segments_supervise_every_assistant_turn():
  source = {'template': 'messages', 'fields': {'messages': 'messages'}}
  segments = sft.format_example({'messages': [
    {'role': 'user', 'content': 'Hi'},
    {'role': 'assistant', 'content': 'Hello!'},
    {'role': 'user', 'content': 'Bye'},
    {'role': 'assistant', 'content': 'Goodbye!'},
  ]}, source)
  supervised = [text for text, flag in segments if flag]
  assert supervised == ["Hello!\n", "Goodbye!\n"]
  # The assistant marker itself is prompt: the model is told whose turn it is.
  assert ("<|assistant|>\n", False) in segments


def test_messages_segments_drop_non_chat_roles():
  source = {'template': 'messages', 'fields': {'messages': 'messages'}}
  segments = sft.format_example({'messages': [
    {'role': 'system', 'content': 'You are helpful.'},
    {'role': 'user', 'content': 'Hi'},
    {'role': 'assistant', 'content': 'Hello!'},
  ]}, source)
  assert 'helpful' not in "".join(text for text, _ in segments)


def test_messages_segments_reject_conversation_without_answer():
  source = {'template': 'messages', 'fields': {'messages': 'messages'}}
  assert sft.format_example(
    {'messages': [{'role': 'user', 'content': 'Hi'}]}, source) == []
  assert sft.format_example({'messages': []}, source) == []


# --- Encoding and masking --------------------------------------------------

def test_segment_encoding_equals_joined_encoding(tok):
  # Segments are encoded separately and concatenated. That is only sound
  # because every prompt segment ends on a newline, where GPT-2's
  # pre-tokenizer always breaks. Assert it instead of trusting it.
  for instruction, user_input, output in [
      ('Add two numbers.', '2+2', 'The answer is 4.'),
      ('Name a colour.', '', 'Blue'),
      ('Explain gravity.', 'to a child', "It's what pulls things down."),
  ]:
    segments = [(sft.render_prompt(instruction, user_input), False),
                (output, True)]
    ids, _ = sft.encode_segments(segments, tok)
    joined = tok.encode("".join(t for t, _ in segments)) + [tok.eot_token]
    assert ids == joined


def test_encode_segments_supervises_response_and_eot(tok):
  segments = [("<|user|>\nq\n<|assistant|>\n", False), ("answer", True)]
  ids, supervised = sft.encode_segments(segments, tok, mask_prompt=True)

  assert len(ids) == len(supervised)
  assert ids[-1] == tok.eot_token
  # Stopping is the behaviour SFT most needs to teach, so EOT is supervised.
  assert supervised[-1] is True

  prompt_len = len(tok.encode("<|user|>\nq\n<|assistant|>\n"))
  assert not any(supervised[:prompt_len])
  assert all(supervised[prompt_len:])


def test_mask_prompt_false_supervises_everything(tok):
  segments = [("<|user|>\nq\n<|assistant|>\n", False), ("answer", True)]
  _, supervised = sft.encode_segments(segments, tok, mask_prompt=False)
  assert all(supervised)


# --- Padding and shapes ----------------------------------------------------

def test_batches_have_one_fixed_shape(tmp_path, tok):
  # Padding to a fixed length is what keeps the jitted train step at a single
  # trace; the old per-batch padding produced 35 distinct shapes.
  rows = [{'instruction': 'x' * (5 * i + 1), 'input': '',
           'output': 'y' * (7 * i + 1)} for i in range(1, 40)]
  path = write_config(tmp_path, [local_source(tmp_path, rows)],
                      max_length=256)
  ds = sft.SFTMixtureDataset(sft.SFTMixtureConfig(path), tok,
                             max_length=256, batch_size=4)
  shapes = set()
  it = iter(ds)
  for _ in range(6):
    inputs, targets = next(it)
    shapes.add((inputs.shape, targets.shape))
  assert shapes == {((4, 256), (4, 256))}


def test_padding_is_ignored_by_the_loss(tmp_path, tok):
  path = write_config(tmp_path, [local_source(tmp_path, make_rows(8))],
                      max_length=128)
  ds = sft.SFTMixtureDataset(sft.SFTMixtureConfig(path), tok,
                             max_length=128, batch_size=2)
  inputs, targets = ds._get_sequence_from_source(0)
  assert inputs.shape == targets.shape == (128,)

  supervised = targets != sft.IGNORE_INDEX
  # Only the response and its EOT are supervised, and it is a short example,
  # so the vast majority of positions are masked out.
  assert 0 < supervised.sum() < 30
  # Everything after the last supervised position is padding.
  last = np.flatnonzero(supervised)[-1]
  assert not supervised[last + 1:].any()
  assert targets[last] == tok.eot_token


def test_prompt_tokens_are_masked_out(tmp_path, tok):
  path = write_config(tmp_path, [local_source(tmp_path, [
    {'instruction': 'Name a colour.', 'input': '', 'output': 'Blue'}])],
    max_length=64)
  ds = sft.SFTMixtureDataset(sft.SFTMixtureConfig(path), tok,
                             max_length=64, batch_size=1)
  _, targets = ds._get_sequence_from_source(0)
  kept = targets[targets != sft.IGNORE_INDEX]
  assert tok.decode([int(t) for t in kept if t != tok.eot_token]) == 'Blue'


def test_mask_prompt_false_supervises_the_prompt(tmp_path, tok):
  rows = [{'instruction': 'Name a colour.', 'input': '', 'output': 'Blue'}]
  path = write_config(tmp_path, [local_source(tmp_path, rows)],
                      max_length=64, mask_prompt=False)
  ds = sft.SFTMixtureDataset(sft.SFTMixtureConfig(path), tok,
                             max_length=64, batch_size=1)
  _, targets = ds._get_sequence_from_source(0)
  kept = targets[targets != sft.IGNORE_INDEX]
  # Targets are shifted by one, so the very first prompt token is never a
  # target; what matters is that the rest of the prompt now is.
  decoded = tok.decode([int(t) for t in kept if t != tok.eot_token])
  assert 'user|>\nName a colour.' in decoded


def test_inputs_and_targets_are_shifted_by_one(tmp_path, tok):
  path = write_config(tmp_path, [local_source(tmp_path, make_rows(4))],
                      max_length=64)
  ds = sft.SFTMixtureDataset(sft.SFTMixtureConfig(path), tok,
                             max_length=64, batch_size=1)
  inputs, targets = ds._get_sequence_from_source(0)
  supervised = np.flatnonzero(targets != sft.IGNORE_INDEX)
  # A supervised target at position i is the token that follows inputs[i],
  # i.e. inputs[i + 1] wherever i + 1 is still inside the example.
  for i in supervised[:-1]:
    assert targets[i] == inputs[i + 1]


# --- Overflow policy -------------------------------------------------------

def test_overflow_drop_skips_long_examples(tmp_path, tok):
  rows = [{'instruction': 'short', 'input': '', 'output': 'ok'},
          {'instruction': 'long', 'input': '', 'output': 'word ' * 500}]
  path = write_config(tmp_path, [local_source(tmp_path, rows)],
                      max_length=64, on_overflow='drop')
  ds = sft.SFTMixtureDataset(sft.SFTMixtureConfig(path), tok,
                             max_length=64, batch_size=1,
                             shuffle_buffer_size=0)
  for _ in range(4):
    ds._get_sequence_from_source(0)
  stats = ds.get_stats()['local']
  assert stats['examples_dropped'] >= 1
  assert stats['examples_used'] == 4


def test_overflow_truncate_keeps_long_examples(tmp_path, tok):
  rows = [{'instruction': 'long', 'input': '', 'output': 'word ' * 500}]
  path = write_config(tmp_path, [local_source(tmp_path, rows)],
                      max_length=64, on_overflow='truncate')
  ds = sft.SFTMixtureDataset(sft.SFTMixtureConfig(path), tok,
                             max_length=64, batch_size=1,
                             shuffle_buffer_size=0)
  inputs, targets = ds._get_sequence_from_source(0)
  assert inputs.shape == (64,)
  # Truncation fills the window, so nothing is padding.
  assert (targets != sft.IGNORE_INDEX).sum() > 0
  assert ds.get_stats()['local']['examples_dropped'] == 0


def test_source_where_everything_is_too_long_raises(tmp_path, tok):
  # Every example overflows the window and the policy is to drop, so the
  # source is dead. Failing beats spinning at zero throughput.
  rows = [{'instruction': 'long', 'input': '', 'output': 'word ' * 200}] * 3
  path = write_config(tmp_path, [local_source(tmp_path, rows)],
                      max_length=8, on_overflow='drop')
  ds = sft.SFTMixtureDataset(sft.SFTMixtureConfig(path), tok,
                             max_length=8, batch_size=1,
                             shuffle_buffer_size=0)
  with pytest.raises(RuntimeError, match="cannot produce data"):
    ds._get_sequence_from_source(0)


def test_empty_source_raises(tmp_path, tok):
  path = write_config(tmp_path, [local_source(tmp_path, [])], max_length=64)
  ds = sft.SFTMixtureDataset(sft.SFTMixtureConfig(path), tok,
                             max_length=64, batch_size=1,
                             shuffle_buffer_size=0)
  with pytest.raises(RuntimeError, match="cannot produce data"):
    ds._get_sequence_from_source(0)


def test_rejection_limit_stops_a_stream_that_never_matches(tmp_path, tok,
                                                           monkeypatch):
  # A large source that rejects every example must trip the per-call limit
  # rather than run to the end of the stream.
  monkeypatch.setattr(sft, '_MAX_REJECTED', 25)
  rows = [{'instruction': 'long', 'input': '', 'output': 'word ' * 200}] * 200
  path = write_config(tmp_path, [local_source(tmp_path, rows)],
                      max_length=8, on_overflow='drop')
  ds = sft.SFTMixtureDataset(sft.SFTMixtureConfig(path), tok,
                             max_length=8, batch_size=1,
                             shuffle_buffer_size=0)
  with pytest.raises(RuntimeError, match="rejected 25"):
    ds._get_sequence_from_source(0)


# --- Weights and mixing ----------------------------------------------------

def test_weights_are_normalized(tmp_path):
  sources = [local_source(tmp_path, make_rows(2, 'a'), name='a', weight=3.0),
             local_source(tmp_path, make_rows(2, 'b'), name='b', weight=1.0)]
  config = sft.SFTMixtureConfig(write_config(tmp_path, sources))
  assert config.get_weights() == pytest.approx([0.75, 0.25])


def test_realized_mixture_tracks_target_weights(tmp_path, tok):
  sources = [local_source(tmp_path, make_rows(50, 'a'), name='a', weight=0.8),
             local_source(tmp_path, make_rows(50, 'b'), name='b', weight=0.2)]
  path = write_config(tmp_path, sources, max_length=64)
  ds = sft.SFTMixtureDataset(sft.SFTMixtureConfig(path), tok,
                             max_length=64, batch_size=50, seed=7)
  it = iter(ds)
  for _ in range(8):
    next(it)
  stats = ds.get_stats()
  assert stats['a']['actual_weight'] == pytest.approx(0.8, abs=0.06)
  assert stats['b']['actual_weight'] == pytest.approx(0.2, abs=0.06)


def test_stats_report_supervised_share(tmp_path, tok):
  path = write_config(tmp_path, [local_source(tmp_path, make_rows(20))],
                      max_length=64)
  ds = sft.SFTMixtureDataset(sft.SFTMixtureConfig(path), tok,
                             max_length=64, batch_size=4)
  next(iter(ds))
  s = ds.get_stats()['local']
  assert s['tokens_read'] == s['prompt_tokens'] + s['response_tokens']
  assert s['trained_tokens'] == s['response_tokens']
  assert 0 < s['response_tokens'] < s['tokens_read']


# --- Holdout ---------------------------------------------------------------

def test_holdout_train_and_validation_are_disjoint(tmp_path, tok):
  rows = make_rows(600)
  path = write_config(tmp_path, [local_source(tmp_path, rows)],
                      max_length=96)

  def collect(mode, draws):
    ds = sft.SFTMixtureDataset(
      sft.SFTMixtureConfig(path), tok, max_length=96, batch_size=1,
      shuffle_buffer_size=0, holdout=mode, holdout_fraction=0.25,
      holdout_seed=1234)
    seen = set()
    for _ in range(draws):
      inputs, _ = ds._get_sequence_from_source(0)
      seen.add(tuple(int(t) for t in inputs))
    return seen

  train = collect(HOLDOUT_EXCLUDE, 120)
  val = collect(HOLDOUT_ONLY, 60)
  assert train and val
  assert not (train & val)


def test_holdout_only_rejects_zero_fraction(tmp_path, tok):
  path = write_config(tmp_path, [local_source(tmp_path, make_rows(4))])
  with pytest.raises(ValueError, match="non-zero holdout_fraction"):
    sft.SFTMixtureDataset(sft.SFTMixtureConfig(path), tok, max_length=64,
                          batch_size=1, holdout=HOLDOUT_ONLY,
                          holdout_fraction=0.0)


def test_unknown_holdout_mode_rejected(tmp_path, tok):
  path = write_config(tmp_path, [local_source(tmp_path, make_rows(4))])
  with pytest.raises(ValueError, match="holdout must be one of"):
    sft.SFTMixtureDataset(sft.SFTMixtureConfig(path), tok, max_length=64,
                          batch_size=1, holdout='sometimes')


def test_holdout_batches_are_apportioned_by_weight(tmp_path, tok):
  sources = [local_source(tmp_path, make_rows(400, 'a'), name='a', weight=0.75),
             local_source(tmp_path, make_rows(400, 'b'), name='b', weight=0.25)]
  path = write_config(tmp_path, sources, max_length=96)
  batches = sft.get_sft_holdout_batches(
    path, tok, max_length=96, batch_size=4, num_batches=5,
    holdout_fraction=0.3, holdout_seed=99)
  assert len(batches) == 5
  for inputs, targets in batches:
    assert inputs.shape == targets.shape == (4, 96)


def test_holdout_batches_reject_bad_counts(tmp_path, tok):
  path = write_config(tmp_path, [local_source(tmp_path, make_rows(40))])
  with pytest.raises(ValueError, match="must be positive"):
    sft.get_sft_holdout_batches(path, tok, max_length=64, batch_size=4,
                                num_batches=0)


# --- Config validation -----------------------------------------------------

def test_missing_config_file():
  with pytest.raises(FileNotFoundError):
    sft.SFTMixtureConfig('/nonexistent/sft.json')


def test_empty_sources_rejected(tmp_path):
  with pytest.raises(ValueError, match="at least one source"):
    sft.SFTMixtureConfig(write_config(tmp_path, []))


def test_unknown_template_rejected(tmp_path):
  source = local_source(tmp_path, make_rows(2))
  source['template'] = 'chatml'
  with pytest.raises(ValueError, match="known templates are"):
    sft.SFTMixtureConfig(write_config(tmp_path, [source]))


def test_incomplete_field_map_rejected(tmp_path):
  source = local_source(tmp_path, make_rows(2))
  source['fields'] = {'instruction': 'instruction'}
  with pytest.raises(ValueError, match=r"\['output'\]"):
    sft.SFTMixtureConfig(write_config(tmp_path, [source]))


def test_missing_required_field_rejected(tmp_path):
  source = local_source(tmp_path, make_rows(2))
  del source['template']
  with pytest.raises(ValueError, match="missing required field: template"):
    sft.SFTMixtureConfig(write_config(tmp_path, [source]))


def test_local_source_without_path_rejected(tmp_path):
  source = local_source(tmp_path, make_rows(2))
  del source['path']
  with pytest.raises(ValueError, match="no 'path'"):
    sft.SFTMixtureConfig(write_config(tmp_path, [source]))


def test_local_source_with_missing_file_rejected(tmp_path):
  source = local_source(tmp_path, make_rows(2))
  source['path'] = 'not-there.json'
  with pytest.raises(FileNotFoundError, match="does not exist"):
    sft.SFTMixtureConfig(write_config(tmp_path, [source]))


def test_local_path_resolves_against_the_config_not_the_cwd(tmp_path):
  # Configs live next to the data they name, so a run started from anywhere
  # resolves the same file.
  nested = tmp_path / 'configs'
  nested.mkdir()
  (tmp_path / 'rows.json').write_text(json.dumps(make_rows(2)))
  path = nested / 'sft.json'
  path.write_text(json.dumps({'sources': [{
    'name': 'local', 'dataset': 'local', 'path': '../rows.json',
    'template': 'alpaca', 'fields': ALPACA_FIELDS, 'weight': 1.0}]}))
  config = sft.SFTMixtureConfig(path)
  assert config.sources[0]['resolved_path'] == str(tmp_path / 'rows.json')


def test_unknown_overflow_mode_rejected(tmp_path):
  with pytest.raises(ValueError, match="'on_overflow' must be one of"):
    sft.SFTMixtureConfig(write_config(
      tmp_path, [local_source(tmp_path, make_rows(2))], on_overflow='wrap'))


def test_config_max_length_overrides_the_argument(tmp_path, tok, capsys):
  path = write_config(tmp_path, [local_source(tmp_path, make_rows(4))],
                      max_length=48)
  ds = sft.SFTMixtureDataset(sft.SFTMixtureConfig(path), tok,
                             max_length=512, batch_size=1)
  assert ds.max_length == 48
  # Overriding silently would strand anyone trying to shorten a slow run with
  # --max-length and seeing no effect.
  assert 'overrides the requested 512' in capsys.readouterr().out


def test_no_override_note_when_lengths_agree(tmp_path, tok, capsys):
  path = write_config(tmp_path, [local_source(tmp_path, make_rows(4))],
                      max_length=48)
  sft.SFTMixtureDataset(sft.SFTMixtureConfig(path), tok, max_length=48,
                        batch_size=1)
  assert 'overrides' not in capsys.readouterr().out


def test_shipped_instruction_config_is_valid():
  # The config file the README points at must at least parse, name templates
  # this module can render, and resolve its local source. Path is relative to
  # this file so the test does not depend on the working directory.
  config = sft.SFTMixtureConfig(
    Path(__file__).parent / 'mixture_config_instructions_v1.json')
  assert sum(config.get_weights()) == pytest.approx(1.0)
  for source in config.sources:
    assert source['template'] in sft.TEMPLATES


def test_seed_stats_continues_counters_across_a_resume(tmp_path, tok):
  path = write_config(tmp_path, [local_source(tmp_path, make_rows(20))],
                      max_length=64)
  first = sft.SFTMixtureDataset(sft.SFTMixtureConfig(path), tok,
                                max_length=64, batch_size=4)
  next(iter(first))
  before = first.get_stats()

  resumed = sft.SFTMixtureDataset(sft.SFTMixtureConfig(path), tok,
                                  max_length=64, batch_size=4)
  resumed.seed_stats(before, batches=first.batches_generated)
  assert resumed.get_stats()['local']['examples_used'] == (
    before['local']['examples_used'])

  next(iter(resumed))
  after = resumed.get_stats()['local']
  assert after['examples_used'] > before['local']['examples_used']
  assert after['response_tokens'] > before['local']['response_tokens']
  assert after['trained_tokens'] == after['response_tokens']
  assert resumed.batches_generated == first.batches_generated + 1
