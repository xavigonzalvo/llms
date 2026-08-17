"""Tests for the trainer command generator."""

import pytest

import generate_trainer_call as gen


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
                      ['gen', '1m', '--config-name', 'instructions'])
  with pytest.raises(SystemExit, match="needs --load-from"):
    gen.main()


def test_instructions_command_carries_load_from(tmp_path, monkeypatch, capsys):
  touch(tmp_path, 'checkpoint_final.pkl')
  monkeypatch.setattr('sys.argv', [
    'gen', '1m', '--config-name', 'instructions', '--load-from', str(tmp_path)])
  gen.main()
  out = capsys.readouterr().out
  assert f"--load-from {tmp_path / 'checkpoint_final.pkl'}" in out
  assert '--task-name instruction_tuning' in out
  assert '--mixture-config mixture_config_instructions.json' in out


def test_token_budget_drives_instruction_steps(tmp_path, monkeypatch, capsys):
  # These used to be pinned to 250 steps regardless of the budget.
  touch(tmp_path, 'checkpoint_final.pkl')

  def steps_for(budget):
    monkeypatch.setattr('sys.argv', [
      'gen', budget, '--config-name', 'instructions',
      '--load-from', str(tmp_path)])
    gen.main()
    out = capsys.readouterr().out
    return int(out.split('--train-steps ')[1].split()[0])

  # batch 10 x accum 4 x length 512 = 20,480 tokens per optimizer step.
  assert steps_for('5m') == 244
  assert steps_for('50m') == 2441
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
  if preset == 'instructions':
    argv += ['--load-from', str(tmp_path)]
  monkeypatch.setattr('sys.argv', argv)
  gen.main()
  out = capsys.readouterr().out
  return (int(out.split('--warmup-steps ')[1].split()[0]),
          int(out.split('--train-steps ')[1].split()[0]),
          out)


def test_short_run_scales_the_preset_warmup_down(tmp_path, monkeypatch,
                                                 capsys):
  # 200k / (10 x 4 x 512) = 9 steps, against the preset's 40 warmup steps. The
  # trainer rejects warmup >= steps, so the generator must not emit it.
  touch(tmp_path, 'checkpoint_final.pkl')
  warmup, steps, out = warmup_and_steps(tmp_path, monkeypatch, capsys, '200k',
                                        'instructions')
  assert steps == 9
  assert warmup == 2
  assert warmup < steps
  assert 'too short for the preset' in out


def test_warmup_never_reaches_the_step_count(tmp_path, monkeypatch, capsys):
  touch(tmp_path, 'checkpoint_final.pkl')
  for budget in ['60k', '100k', '200k', '500k', '1m', '5m']:
    warmup, steps, _ = warmup_and_steps(tmp_path, monkeypatch, capsys, budget,
                                        'instructions')
    assert 1 <= warmup < steps, f"{budget}: warmup {warmup}, steps {steps}"


def test_adequate_budget_keeps_the_preset_warmup(tmp_path, monkeypatch,
                                                 capsys):
  touch(tmp_path, 'checkpoint_final.pkl')
  # The cap is steps // 4, so keeping the preset's 40 needs >= 160 steps,
  # i.e. >= 3.3M tokens at 20,480 per step.
  for budget in ['5m', '50m']:
    warmup, _, out = warmup_and_steps(tmp_path, monkeypatch, capsys, budget,
                                      'instructions')
    assert warmup == 40
    assert 'too short for the preset' not in out


def test_documented_pretraining_warmup_is_unchanged(monkeypatch, capsys):
  # 8b, not the 2b this run was originally recorded as: since 2026-08-17 a
  # budget counts tokens streamed rather than micro-batches, and the run
  # streamed 4x what it asked for. Same 390,625 steps, same command.
  warmup, steps, _ = warmup_and_steps(None, monkeypatch, capsys, '8b', 'large')
  assert (warmup, steps) == (4000, 390625)


def test_budget_smaller_than_one_step_is_refused(tmp_path, monkeypatch):
  touch(tmp_path, 'checkpoint_final.pkl')
  monkeypatch.setattr('sys.argv', [
    'gen', '1k', '--config-name', 'instructions', '--load-from', str(tmp_path)])
  with pytest.raises(SystemExit, match="less than one step"):
    gen.main()


def test_summary_reports_streamed_tokens_and_examples(tmp_path, monkeypatch,
                                                      capsys):
  touch(tmp_path, 'checkpoint_final.pkl')
  monkeypatch.setattr('sys.argv', [
    'gen', '5m', '--config-name', 'instructions', '--load-from', str(tmp_path)])
  gen.main()
  out = capsys.readouterr().out
  # 244 steps x effective batch 40 x length 512, and 244 x 40 examples.
  assert 'Tokens actually streamed: 4,997,120' in out
  assert 'Examples drawn:           9,760' in out


def test_streamed_tokens_now_land_on_the_requested_budget(monkeypatch, capsys):
  # The whole point of folding grad_accum into the steps formula: what comes
  # out matches what was asked for, short only of one partial step.
  monkeypatch.setattr('sys.argv', ['gen', '8b', '--config-name', 'large'])
  gen.main()
  out = capsys.readouterr().out
  assert 'Tokens actually streamed: 8,000,000,000' in out
  assert 'short of the' not in out


def test_pretraining_summary_omits_the_example_count(monkeypatch, capsys):
  monkeypatch.setattr('sys.argv', ['gen', '8b', '--config-name', 'large'])
  gen.main()
  assert 'Examples drawn' not in capsys.readouterr().out


def test_documented_pretraining_budget_is_unchanged(monkeypatch, capsys):
  # The README and release_weights record 390,625 steps for this run; the
  # steps formula must keep producing it. The budget that names it changed
  # from 2b to 8b on 2026-08-17 -- see calculate_steps.
  monkeypatch.setattr('sys.argv', ['gen', '8b', '--config-name', 'large'])
  gen.main()
  assert '--train-steps 390625' in capsys.readouterr().out


def test_pretraining_command_needs_no_checkpoint(monkeypatch, capsys):
  monkeypatch.setattr('sys.argv', ['gen', '2b', '--config-name', 'large'])
  gen.main()
  out = capsys.readouterr().out
  assert '--load-from' not in out
  assert '--mixture-config mixture_config_large.json' in out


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
  monkeypatch.setattr('sys.argv', ['gen', '10b', '--config-name', 'large_bf16'])
  gen.main()
  out = capsys.readouterr().out
  assert 'Effective tokens/step:    524,288' in out
  assert '--train-steps 19073' in out
  assert '--batch-size 16' in out
  assert '--gradient-accumulation-steps 64' in out


def test_presets_pin_their_dtype_explicitly(monkeypatch, capsys):
  # trainer.py defaults to bfloat16, so a preset that says nothing would
  # silently change precision. 'large' exists to reproduce older runs.
  for preset, dtype in [('large', 'float32'), ('large_bf16', 'bfloat16')]:
    monkeypatch.setattr('sys.argv', ['gen', '10b', '--config-name', preset])
    gen.main()
    assert f'--dtype {dtype}' in capsys.readouterr().out


def test_bf16_preset_writes_to_its_own_directory(monkeypatch, capsys):
  # Sharing checkpoints_large would interleave two runs' checkpoints in one
  # directory, and resolve_checkpoint would then pick across both.
  monkeypatch.setattr('sys.argv', ['gen', '10b', '--config-name', 'large_bf16'])
  gen.main()
  out = capsys.readouterr().out
  assert '--checkpoint-dir ./checkpoints_large_bf16' in out
  assert '--logdir ./checkpoints_large_bf16/' in out


def test_budget_below_one_accumulated_step_is_refused(monkeypatch):
  # 524,288 tokens per step means a 100k budget buys nothing, even though it
  # is larger than one micro-batch of 8,192.
  monkeypatch.setattr('sys.argv', ['gen', '100k', '--config-name',
                                   'large_bf16'])
  with pytest.raises(SystemExit, match='less than one step of 524,288'):
    gen.main()


def test_presets_are_not_mutated_across_calls(tmp_path, monkeypatch, capsys):
  # main() copies the preset before adding load_from; without that the second
  # invocation would inherit the first one's checkpoint.
  touch(tmp_path, 'checkpoint_final.pkl')
  monkeypatch.setattr('sys.argv', [
    'gen', '1m', '--config-name', 'instructions', '--load-from', str(tmp_path)])
  gen.main()
  capsys.readouterr()

  monkeypatch.setattr('sys.argv', ['gen', '2b', '--config-name', 'large'])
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
