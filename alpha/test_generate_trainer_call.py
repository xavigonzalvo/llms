"""Tests for the trainer command generator."""

import re

import jax
import pytest

import generate_trainer_call as gen
from lib import model_configs
from lib.model import GPTModel, create_model_params


def touch(directory, *names):
  """Create empty files in a directory.

  Args:
    directory: Directory to create them in
    *names: File names

  Returns:
    The directory
  """
  for name in names:
    (directory / name).touch()
  return directory


# --- Checkpoint resolution -------------------------------------------------

def test_directory_resolves_to_final_checkpoint(tmp_path):
  touch(tmp_path, 'checkpoint_final.pkl', 'checkpoint_7812.pkl')
  assert gen.resolve_checkpoint(tmp_path) == tmp_path / 'checkpoint_final.pkl'


def test_interrupted_run_resolves_to_the_furthest_step(tmp_path):
  # Lexicographically 'checkpoint_100000' sorts before 'checkpoint_7812', so
  # this only works if the sort is numeric.
  touch(tmp_path, 'checkpoint_7812.pkl', 'checkpoint_100000.pkl',
        'checkpoint_0004.pkl')
  assert gen.resolve_checkpoint(tmp_path) == tmp_path / 'checkpoint_100000.pkl'


def test_final_wins_over_a_higher_numbered_checkpoint(tmp_path):
  touch(tmp_path, 'checkpoint_final.pkl', 'checkpoint_999999.pkl')
  assert gen.resolve_checkpoint(tmp_path) == tmp_path / 'checkpoint_final.pkl'


def test_explicit_file_is_used_as_given(tmp_path):
  touch(tmp_path, 'checkpoint_final.pkl', 'checkpoint_7812.pkl')
  target = tmp_path / 'checkpoint_7812.pkl'
  assert gen.resolve_checkpoint(target) == target


def test_directory_without_checkpoints_is_refused(tmp_path):
  with pytest.raises(SystemExit, match="no checkpoint_.*pkl files"):
    gen.resolve_checkpoint(tmp_path)


def test_nonexistent_path_is_refused(tmp_path):
  with pytest.raises(SystemExit, match="neither a checkpoint file"):
    gen.resolve_checkpoint(tmp_path / 'not-there')


def test_checkpoint_step_ranks_final_below_every_number(tmp_path):
  assert gen.checkpoint_step(tmp_path / 'checkpoint_final.pkl') == -1
  assert gen.checkpoint_step(tmp_path / 'checkpoint_0004.pkl') == 4


# --- Command generation ----------------------------------------------------

def test_instructions_config_requires_a_starting_checkpoint(monkeypatch,
                                                            capsys):
  # Without it the command would pretrain from random init for 250 steps.
  monkeypatch.setattr('sys.argv',
                      ['gen', '1m', '--config-name',
                       'gpt124m_ctx512_instructions_bf16'])
  with pytest.raises(SystemExit, match="needs --load-from"):
    gen.main()


def test_instructions_command_carries_load_from(tmp_path, monkeypatch, capsys):
  touch(tmp_path, 'checkpoint_final.pkl')
  monkeypatch.setattr('sys.argv', [
    'gen', '1m', '--config-name', 'gpt124m_ctx512_instructions_bf16',
    '--load-from', str(tmp_path)])
  gen.main()
  out = capsys.readouterr().out
  assert f"--load-from {tmp_path / 'checkpoint_final.pkl'}" in out
  assert '--task-name instruction_tuning' in out
  assert '--mixture-config mixture_config_instructions_v1.json' in out


def test_token_budget_drives_instruction_steps(tmp_path, monkeypatch, capsys):
  # These used to be pinned to 250 steps regardless of the budget.
  touch(tmp_path, 'checkpoint_final.pkl')

  def steps_for(budget):
    monkeypatch.setattr('sys.argv', [
      'gen', budget, '--config-name', 'gpt124m_ctx512_instructions_bf16',
      '--load-from', str(tmp_path)])
    gen.main()
    out = capsys.readouterr().out
    return int(out.split('--train-steps ')[1].split()[0])

  # batch 16 x accum 4 x length 512 = 32,768 tokens per optimizer step.
  assert steps_for('5m') == 152
  assert steps_for('50m') == 1525
  assert steps_for('5m') != 250


def warmup_and_steps(tmp_path, monkeypatch, capsys, budget, preset):
  """Generate a command and return its (warmup_steps, train_steps, output).

  Args:
    tmp_path: Directory holding a checkpoint, for presets that need one
    monkeypatch: pytest monkeypatch fixture
    capsys: pytest capsys fixture
    budget: Token budget string
    preset: Config preset name

  Returns:
    Tuple of (warmup_steps, train_steps, captured stdout)
  """
  argv = ['gen', budget, '--config-name', preset]
  # Keyed off the preset's task rather than its name, so a second model's
  # fine-tuning preset works here without editing this helper.
  if gen.TRAINING_CONFIGS[preset].get('task_name') == 'instruction_tuning':
    argv += ['--load-from', str(tmp_path)]
  monkeypatch.setattr('sys.argv', argv)
  gen.main()
  out = capsys.readouterr().out
  return (int(out.split('--warmup-steps ')[1].split()[0]),
          int(out.split('--train-steps ')[1].split()[0]),
          out)


def test_fine_tuning_warmup_tracks_the_budget(tmp_path, monkeypatch, capsys):
  """The point of warmup_frac: one preset, one schedule shape, any budget.

  A literal warmup_steps made the schedule a function of the budget -- the 40
  this preset used to carry was 16% of a 5m run and 0.8% of a 100m one.
  """
  touch(tmp_path, 'checkpoint_final.pkl')
  # 32,768 tokens per step, warmup_frac 0.03.
  for budget, steps_expected, warmup_expected in [('50m', 1525, 46),
                                                  ('200m', 6103, 183),
                                                  ('1b', 30517, 916)]:
    warmup, steps, out = warmup_and_steps(tmp_path, monkeypatch, capsys,
                                          budget,
                                          'gpt124m_ctx512_instructions_bf16')
    assert (steps, warmup) == (steps_expected, warmup_expected), budget
    assert f'({100 * warmup / steps:.1f}% of the run)' in out
    assert 'NOTE:' not in out


def test_short_run_falls_back_to_the_warmup_floor(tmp_path, monkeypatch,
                                                  capsys):
  # 5m / 32,768 = 152 steps. 3% of that is 5, which is a step change in LR
  # rather than a ramp, so MIN_WARMUP_STEPS takes over.
  touch(tmp_path, 'checkpoint_final.pkl')
  warmup, steps, out = warmup_and_steps(tmp_path, monkeypatch, capsys, '5m',
                                        'gpt124m_ctx512_instructions_bf16')
  assert (steps, warmup) == (152, gen.MIN_WARMUP_STEPS)
  assert 'NOTE:' not in out


def test_run_too_short_for_the_floor_is_capped(tmp_path, monkeypatch, capsys):
  # 200k / 32,768 = 6 steps, under the 20-step floor. The trainer rejects
  # warmup >= steps, so the generator must cap rather than emit the floor.
  touch(tmp_path, 'checkpoint_final.pkl')
  warmup, steps, out = warmup_and_steps(tmp_path, monkeypatch, capsys, '200k',
                                        'gpt124m_ctx512_instructions_bf16')
  assert (steps, warmup) == (6, 1)
  assert 'too short to warm up over the 20-step minimum' in out


def test_warmup_never_reaches_the_step_count(tmp_path, monkeypatch, capsys):
  # trainer.py raises unless train_steps > warmup_steps. 60k buys a single
  # step, where the only warmup that satisfies that is 0.
  touch(tmp_path, 'checkpoint_final.pkl')
  for budget in ['60k', '100k', '200k', '500k', '1m', '5m', '50m']:
    warmup, steps, _ = warmup_and_steps(tmp_path, monkeypatch, capsys, budget,
                                        'gpt124m_ctx512_instructions_bf16')
    assert 0 <= warmup < steps, f"{budget}: warmup {warmup}, steps {steps}"


def test_warmup_frac_never_reaches_the_command_line(tmp_path, monkeypatch,
                                                    capsys):
  # It is a preset field, not a trainer.py flag: the generic key -> --flag loop
  # would otherwise emit --warmup-frac 0.03 and trainer.py would reject it.
  touch(tmp_path, 'checkpoint_final.pkl')
  _, _, out = warmup_and_steps(tmp_path, monkeypatch, capsys, '50m',
                               'gpt124m_ctx512_instructions_bf16')
  assert '--warmup-frac' not in out


def test_every_preset_declares_its_warmup_as_a_fraction(monkeypatch, capsys):
  """One warmup strategy for the whole table, as of 2026-11-22.

  A literal count makes one preset name denote a different schedule at every
  budget, which is how the 124M bf16 preset came to carry 200 steps while the
  README documented 715 for the same run. resolve_warmup_steps refuses a
  literal, so a preset reverting to one fails at generation time rather than
  quietly reintroducing a budget-dependent schedule.
  """
  for name, config in gen.TRAINING_CONFIGS.items():
    assert 'warmup_frac' in config, f"{name} declares no warmup_frac"
    assert 'warmup_steps' not in config, (
      f"{name} declares a literal warmup_steps; warmup is a fraction")

  for broken in [{'warmup_frac': 0.03, 'warmup_steps': 40},
                 {'warmup_steps': 40}, {}]:
    with pytest.raises(SystemExit, match="'warmup_frac'"):
      gen.resolve_warmup_steps(1000, broken)


def test_pretraining_warmup_follows_the_budget_too(monkeypatch, capsys):
  """Pretraining presets took a fraction like the rest of the table in 11/2026.

  The step counts are the documented ones and must not move -- 8b, not the 2b
  this run was originally recorded as, since a budget has counted tokens
  streamed rather than micro-batches since 2026-08-17. The warmups did move,
  from literal counts to 3% of the run: 4000 -> 11,719 for fp32 and 200 -> 572
  for bf16. At these two budgets both land closer to GPT-3's 375M warmup
  *tokens* than the literals did (240M and 300M against 82M and 105M), but
  that is a property of these budgets rather than of the fraction: 3% holds a
  constant share, not a constant token count. See resolve_warmup_steps.
  """
  for budget, preset, expected in [('8b', 'gpt124m_ctx512_fp32',
                                    (11719, 390625)),
                                   ('10b', 'gpt124m_ctx512_bf16', (572, 19073))]:
    assert warmup_and_steps(None, monkeypatch, capsys, budget,
                            preset)[:2] == expected, preset


def test_budget_smaller_than_one_step_is_refused(tmp_path, monkeypatch):
  touch(tmp_path, 'checkpoint_final.pkl')
  monkeypatch.setattr('sys.argv', [
    'gen', '1k', '--config-name', 'gpt124m_ctx512_instructions_bf16',
    '--load-from', str(tmp_path)])
  with pytest.raises(SystemExit, match="less than one step"):
    gen.main()


def test_summary_reports_streamed_tokens_and_examples(tmp_path, monkeypatch,
                                                      capsys):
  touch(tmp_path, 'checkpoint_final.pkl')
  monkeypatch.setattr('sys.argv', [
    'gen', '5m', '--config-name', 'gpt124m_ctx512_instructions_bf16',
    '--load-from', str(tmp_path)])
  gen.main()
  out = capsys.readouterr().out
  # 152 steps x effective batch 64 x length 512, and 152 x 64 examples.
  assert 'Tokens actually streamed: 4,980,736' in out
  assert 'Examples drawn:           9,728' in out


def test_streamed_tokens_now_land_on_the_requested_budget(monkeypatch, capsys):
  # The whole point of folding grad_accum into the steps formula: what comes
  # out matches what was asked for, short only of one partial step.
  monkeypatch.setattr('sys.argv',
                      ['gen', '8b', '--config-name', 'gpt124m_ctx512_fp32'])
  gen.main()
  out = capsys.readouterr().out
  assert 'Tokens actually streamed: 8,000,000,000' in out
  assert 'short of the' not in out


def test_pretraining_summary_omits_the_example_count(monkeypatch, capsys):
  monkeypatch.setattr('sys.argv',
                      ['gen', '8b', '--config-name', 'gpt124m_ctx512_fp32'])
  gen.main()
  assert 'Examples drawn' not in capsys.readouterr().out


def test_documented_pretraining_budget_is_unchanged(monkeypatch, capsys):
  # The README and release_weights record 390,625 steps for this run; the
  # steps formula must keep producing it. The budget that names it changed
  # from 2b to 8b on 2026-08-17 -- see calculate_steps.
  monkeypatch.setattr('sys.argv',
                      ['gen', '8b', '--config-name', 'gpt124m_ctx512_fp32'])
  gen.main()
  assert '--train-steps 390625' in capsys.readouterr().out


def test_pretraining_command_needs_no_checkpoint(monkeypatch, capsys):
  monkeypatch.setattr('sys.argv',
                      ['gen', '2b', '--config-name', 'gpt124m_ctx512_fp32'])
  gen.main()
  out = capsys.readouterr().out
  assert '--load-from' not in out
  assert '--mixture-config mixture_config_pretrain_v1.json' in out


def test_config_name_defaults_to_a_real_preset(monkeypatch, capsys):
  # It used to default to 'default', which is not a key of TRAINING_CONFIGS,
  # so omitting the flag raised KeyError instead of generating a command.
  assert gen.DEFAULT_CONFIG in gen.TRAINING_CONFIGS
  monkeypatch.setattr('sys.argv', ['gen', '10b'])
  gen.main()
  assert '--train-steps 19073' in capsys.readouterr().out


def test_bf16_preset_hits_the_target_tokens_per_step(monkeypatch, capsys):
  # 16 x 64 x 512 = 524,288, the GPT-3 125M / nanoGPT batch. 10B tokens of it
  # is the 19,073 steps recorded in plans/trainer_speed_optimizations.md.
  monkeypatch.setattr('sys.argv',
                      ['gen', '10b', '--config-name', 'gpt124m_ctx512_bf16'])
  gen.main()
  out = capsys.readouterr().out
  assert 'Effective tokens/step:    524,288' in out
  assert '--train-steps 19073' in out
  assert '--batch-size 16' in out
  assert '--gradient-accumulation-steps 64' in out


def test_both_pretraining_presets_hold_the_half_million_token_batch(monkeypatch,
                                                                     capsys):
  """GPT-3's 0.5M-token batch is the target for pretraining, at either size.

  Only the 124M preset was pinned before, so the 354M one could have drifted
  silently -- and its comment explicitly asks future editors to hold
  batch_size x gradient_accumulation_steps at 1024 if the measured micro-batch
  optimum moves, which nothing was checking. The fine-tuning presets are
  excluded on purpose: their unit is examples per step, not tokens.
  """
  pretraining = {name: config for name, config in gen.TRAINING_CONFIGS.items()
                 if config.get('task_name') != 'instruction_tuning'
                 and config['dtype'] == 'bfloat16'}
  assert len(pretraining) == 2, sorted(pretraining)

  for name, config in pretraining.items():
    sequences = config['batch_size'] * config['gradient_accumulation_steps']
    assert sequences == 1024, f"{name}: {sequences} sequences per step"
    assert sequences * config['max_length'] == 524_288, name

    monkeypatch.setattr('sys.argv', ['gen', '10b', '--config-name', name])
    gen.main()
    assert 'Effective tokens/step:    524,288' in capsys.readouterr().out, name


# --- The preset naming scheme ----------------------------------------------

def test_every_preset_name_matches_what_it_configures(monkeypatch, capsys):
  """<params>_ctx<context>[_task]_<dtype> has to describe the actual preset.

  The name is the only thing most callers read, so a preset whose name and
  contents disagree is worse than one with no name at all. This checks the two
  components that can silently drift: the context, against the context_length
  of the architecture model_name selects, and the dtype.
  """
  for name, config in gen.TRAINING_CONFIGS.items():
    params, context, dtype = re.match(
      r'gpt(\d+)m_ctx(\d+)(?:_[a-z]+)*_(bf16|fp32)$', name).groups()

    model = model_configs.get_config(config['model_name'])
    assert model['context_length'] == int(context), (
      f"{name} says ctx{context}, but {config['model_name']} has "
      f"context_length {model['context_length']}")

    expected_dtype = {'bf16': 'bfloat16', 'fp32': 'float32'}[dtype]
    assert config['dtype'] == expected_dtype, (
      f"{name} says {dtype}, but the preset sets dtype {config['dtype']}")

    # max_length is a separate knob from the architecture's context_length --
    # nothing in the trainer ties them -- but a preset training on windows
    # longer than the model's positional embeddings would fail at the first
    # batch, so it can never exceed it.
    assert config['max_length'] <= model['context_length'], (
      f"{name} trains on {config['max_length']}-token windows, longer than "
      f"{config['model_name']}'s {model['context_length']}")


def test_preset_parameter_counts_are_honest():
  """The <params> in a preset name is the model's real trainable count.

  Rounded to the nearest million, and measured the way the repo measures it:
  count_trainable_parameters excludes output_proj, which is where the 124M
  figure comes from (allocation is 162,616,320).
  """
  seen = {}
  for name, config in gen.TRAINING_CONFIGS.items():
    claimed = int(re.match(r'gpt(\d+)m_', name).group(1))
    model_name = config['model_name']

    if model_name not in seen:
      model_config = model_configs.get_config(model_name)
      model = GPTModel(model_config)
      params = create_model_params(jax.random.PRNGKey(0), model, model_config)
      seen[model_name], _ = model.count_trainable_parameters(params)

    actual_m = round(seen[model_name] / 1_000_000)
    assert claimed == actual_m, (
      f"{name} claims {claimed}M, but {model_name} has {seen[model_name]:,} "
      f"trainable parameters ({actual_m}M)")


def test_presets_pin_their_dtype_explicitly(monkeypatch, capsys):
  # trainer.py defaults to bfloat16, so a preset that says nothing would
  # silently change precision. 'gpt124m_ctx512_fp32' exists to reproduce
  # older runs.
  for preset, dtype in [('gpt124m_ctx512_fp32', 'float32'),
                        ('gpt124m_ctx512_bf16', 'bfloat16')]:
    monkeypatch.setattr('sys.argv', ['gen', '10b', '--config-name', preset])
    gen.main()
    assert f'--dtype {dtype}' in capsys.readouterr().out


def test_every_preset_writes_under_checkpoints_named_for_itself(monkeypatch,
                                                                 capsys):
  """./checkpoints/checkpoints_<preset>, with logdir the same directory.

  Two presets sharing a directory would interleave their checkpoints and leave
  resolve_checkpoint picking across both; names that match nothing (the bf16
  preset pointed at ./checkpoints_large_bf16, while its run is in
  ./checkpoints/checkpoints_gpt124m_ctx512_bf16) mean reading the table to
  find where a run went. Directories moved onto this convention 2026-11-22.
  """
  for name, config in gen.TRAINING_CONFIGS.items():
    expected = f'./checkpoints/checkpoints_{name}'
    assert config['checkpoint_dir'] == expected, name
    assert config['logdir'] == expected + '/', name


def test_bf16_preset_writes_to_its_own_directory(monkeypatch, capsys):
  # The convention above, through the generated command rather than the table.
  monkeypatch.setattr('sys.argv',
                      ['gen', '10b', '--config-name', 'gpt124m_ctx512_bf16'])
  gen.main()
  out = capsys.readouterr().out
  assert '--checkpoint-dir ./checkpoints/checkpoints_gpt124m_ctx512_bf16' in out
  assert '--logdir ./checkpoints/checkpoints_gpt124m_ctx512_bf16/' in out


def test_budget_below_one_accumulated_step_is_refused(monkeypatch):
  # 524,288 tokens per step means a 100k budget buys nothing, even though it
  # is larger than one micro-batch of 8,192.
  monkeypatch.setattr('sys.argv', ['gen', '100k', '--config-name',
                                   'gpt124m_ctx512_bf16'])
  with pytest.raises(SystemExit, match='less than one step of 524,288'):
    gen.main()


def test_presets_are_not_mutated_across_calls(tmp_path, monkeypatch, capsys):
  # main() copies the preset before adding load_from; without that the second
  # invocation would inherit the first one's checkpoint.
  touch(tmp_path, 'checkpoint_final.pkl')
  monkeypatch.setattr('sys.argv', [
    'gen', '1m', '--config-name', 'gpt124m_ctx512_instructions_bf16',
    '--load-from', str(tmp_path)])
  gen.main()
  capsys.readouterr()

  monkeypatch.setattr('sys.argv',
                      ['gen', '2b', '--config-name', 'gpt124m_ctx512_fp32'])
  gen.main()
  assert '--load-from' not in capsys.readouterr().out


# --- Token parsing ---------------------------------------------------------

@pytest.mark.parametrize('text,expected', [
  ('1000000', 1_000_000),
  ('1_000_000', 1_000_000),
  ('1m', 1_000_000),
  ('2.5b', 2_500_000_000),
  ('100k', 100_000),
])
def test_parse_number(text, expected):
  assert gen.parse_number(text) == expected
