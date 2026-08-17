"""Tests for the JSONL stats log and the viewer's incremental reader.

The point of the format is that a reader can follow a file that is still being
appended to, so most of these tests write a few records, read, write more, and
check that the reader picks up only what is new without losing what it had.
"""

import json

import numpy as np
import pytest

import stats_viewer
from lib import stats_logger
from lib.stats_logger import StatsLogger, read_stats


def make_sources(names_and_weights):
  """Build a stats dict shaped like MixtureDataset.get_stats()."""
  return {
    name: {
      'docs_read': 10,
      'docs_skipped': 1,
      'tokens_read': 1000,
      'sequences_generated': 100,
      'trained_tokens': 51200,
      'actual_weight': weight,
      'target_weight': weight,
      'buffer_size': 42,
      'epoch': 0,
    }
    for name, weight in names_and_weights
  }


def test_logs_run_header_and_scalars(tmp_path):
  path = tmp_path / 'stats.jsonl'
  with StatsLogger(path, total_steps=100, start_step=5, config={'lr': 0.1}) as logger:
    logger.log_scalars(10, {'loss/train': 2.5, 'loss/val': 3.0})

  run = read_stats(path)
  assert run['total_steps'] == 100
  assert run['start_step'] == 5
  assert run['config'] == {'lr': 0.1}
  assert run['scalars']['loss/train'][0][0] == 10
  assert run['scalars']['loss/train'][0][2] == 2.5
  # Wall time is recorded on every record so the viewer can compute an ETA.
  assert run['scalars']['loss/val'][0][1] > 0


def test_directory_path_uses_default_filename(tmp_path):
  logger = StatsLogger(tmp_path)
  logger.close()
  assert logger.path == tmp_path / stats_logger.STATS_FILENAME
  assert logger.path.exists()


def test_creates_missing_parent_directories(tmp_path):
  logger = StatsLogger(tmp_path / 'nested' / 'run' / 'stats.jsonl', total_steps=1)
  logger.close()
  assert (tmp_path / 'nested' / 'run' / 'stats.jsonl').exists()


def test_converts_numpy_scalars(tmp_path):
  path = tmp_path / 'stats.jsonl'
  with StatsLogger(path, total_steps=1) as logger:
    logger.log_scalars(np.int64(3), {'loss/train': np.float32(1.25)})

  run = read_stats(path)
  assert run['scalars']['loss/train'][0][0] == 3
  assert run['scalars']['loss/train'][0][2] == pytest.approx(1.25)


def test_logs_sources(tmp_path):
  path = tmp_path / 'stats.jsonl'
  with StatsLogger(path, total_steps=10) as logger:
    logger.log_sources(4, make_sources([('a', 0.7), ('b', 0.3)]), batches=8)

  run = read_stats(path)
  assert len(run['sources']) == 1
  record = run['sources'][0]
  assert record['step'] == 4
  assert record['batches'] == 8
  assert set(record['sources']) == {'a', 'b'}
  assert record['sources']['a']['target_weight'] == 0.7


def test_logs_checkpoints_and_the_next_due_step(tmp_path):
  path = tmp_path / 'stats.jsonl'
  with StatsLogger(path, total_steps=100) as logger:
    # Announced before anything is written, then updated by each save.
    logger.log_checkpoint(next_step=20)
    logger.log_checkpoint(20, path=tmp_path / 'checkpoint_0020.pkl', next_step=40)

  run = read_stats(path)
  assert run['next_checkpoint'] == 40
  # The announcement carries no step, so only the actual save is listed.
  assert [c['step'] for c in run['checkpoints']] == [20]
  assert run['checkpoints'][0]['path'].endswith('checkpoint_0020.pkl')
  assert run['checkpoints'][0]['wall_time'] > 0


def test_final_checkpoint_clears_the_next_due_step(tmp_path):
  path = tmp_path / 'stats.jsonl'
  with StatsLogger(path, total_steps=100) as logger:
    logger.log_checkpoint(50, next_step=100)
    logger.log_checkpoint(100, path='checkpoint_final.pkl')

  run = read_stats(path)
  assert run['next_checkpoint'] is None
  assert [c['step'] for c in run['checkpoints']] == [50, 100]


def test_resuming_appends_and_keeps_history(tmp_path):
  path = tmp_path / 'stats.jsonl'
  with StatsLogger(path, total_steps=100) as logger:
    logger.log_scalars(10, {'loss/train': 2.0})
  with StatsLogger(path, total_steps=200, start_step=10) as logger:
    logger.log_scalars(20, {'loss/train': 1.5})

  run = read_stats(path)
  assert [p[0] for p in run['scalars']['loss/train']] == [10, 20]
  # The newest header wins: it describes the schedule now running.
  assert run['total_steps'] == 200
  assert run['start_step'] == 10


def test_read_skips_malformed_and_partial_lines(tmp_path):
  path = tmp_path / 'stats.jsonl'
  with StatsLogger(path, total_steps=10) as logger:
    logger.log_scalars(1, {'loss/train': 2.0})
  with open(path, 'a', encoding='utf-8') as f:
    f.write('not json\n')
    f.write('{"type": "scalars", "step": 2, "values": {"loss/tr')  # torn write

  run = read_stats(path)
  assert [p[0] for p in run['scalars']['loss/train']] == [1]


def test_non_numeric_values_are_dropped(tmp_path):
  path = tmp_path / 'stats.jsonl'
  with StatsLogger(path, total_steps=10) as logger:
    logger.log_scalars(1, {'loss/train': 2.0, 'note': 'warmup', 'flag': True})

  run = read_stats(path)
  assert set(run['scalars']) == {'loss/train'}


def test_reader_picks_up_appended_records(tmp_path):
  path = tmp_path / 'stats.jsonl'
  logger = StatsLogger(path, total_steps=100)
  logger.log_scalars(1, {'loss/train': 3.0})

  reader = stats_viewer.RunReader(path)
  assert [p[0] for p in reader.read()['scalars']['loss/train']] == [1]

  logger.log_scalars(2, {'loss/train': 2.0})
  logger.log_scalars(3, {'loss/train': 1.0})
  run = reader.read()
  assert [p[0] for p in run['scalars']['loss/train']] == [1, 2, 3]
  assert run['total_steps'] == 100
  logger.close()


def test_reader_holds_partial_line_until_complete(tmp_path):
  path = tmp_path / 'stats.jsonl'
  record = json.dumps({'type': 'scalars', 'step': 7, 'wall_time': 1.0,
                       'values': {'loss/train': 0.5}})
  with open(path, 'w', encoding='utf-8') as f:
    f.write(record[:20])

  reader = stats_viewer.RunReader(path)
  assert reader.read()['scalars'] == {}

  with open(path, 'a', encoding='utf-8') as f:
    f.write(record[20:] + '\n')
  assert [p[0] for p in reader.read()['scalars']['loss/train']] == [7]


def test_reader_restarts_when_file_is_truncated(tmp_path):
  path = tmp_path / 'stats.jsonl'
  with StatsLogger(path, total_steps=100) as logger:
    logger.log_scalars(1, {'loss/train': 3.0})
    logger.log_scalars(2, {'loss/train': 2.0})

  reader = stats_viewer.RunReader(path)
  assert len(reader.read()['scalars']['loss/train']) == 2

  # A rerun that overwrites the file must not leave the old points stitched on.
  with StatsLogger(path, total_steps=50) as logger:
    pass
  with open(path, 'w', encoding='utf-8') as f:
    f.write(json.dumps({'type': 'run', 'wall_time': 1.0, 'total_steps': 50,
                        'start_step': 0, 'config': {}}) + '\n')

  run = reader.read()
  assert run['scalars'] == {}
  assert run['total_steps'] == 50


def test_find_stats_files_names_runs_by_relative_path(tmp_path):
  (tmp_path / 'run_a').mkdir()
  (tmp_path / 'run_b' / 'nested').mkdir(parents=True)
  (tmp_path / 'run_a' / stats_logger.STATS_FILENAME).write_text('')
  (tmp_path / 'run_b' / 'nested' / stats_logger.STATS_FILENAME).write_text('')
  (tmp_path / 'venv').mkdir()
  (tmp_path / 'venv' / stats_logger.STATS_FILENAME).write_text('')

  found = stats_viewer.find_stats_files(tmp_path)
  assert [name for name, _ in found] == ['run_a', 'run_b/nested']


def test_find_stats_files_accepts_a_file(tmp_path):
  path = tmp_path / 'checkpoints' / 'stats.jsonl'
  path.parent.mkdir()
  path.write_text('')
  assert stats_viewer.find_stats_files(path) == [('checkpoints', path)]


def test_payload_contains_every_run(tmp_path):
  for name in ('run_a', 'run_b'):
    (tmp_path / name).mkdir()
    with StatsLogger(tmp_path / name, total_steps=10) as logger:
      logger.log_scalars(1, {'loss/train': 1.0})
      logger.log_sources(1, make_sources([('a', 1.0)]), batches=1)
      logger.log_checkpoint(1, path='checkpoint_0001.pkl', next_step=5)

  payload = stats_viewer.StatsData(tmp_path).payload()
  assert sorted(run['name'] for run in payload['runs']) == ['run_a', 'run_b']
  for run in payload['runs']:
    assert run['total_steps'] == 10
    assert run['scalars']['loss/train'][0][2] == 1.0
    assert run['sources'][0]['sources']['a']['epoch'] == 0
    assert run['checkpoints'][0]['step'] == 1
    assert run['next_checkpoint'] == 5
    assert run['updated'] > 0
  # The payload is what gets served, so it has to survive JSON encoding.
  json.dumps(payload)


def test_payload_reuses_readers_across_polls(tmp_path):
  with StatsLogger(tmp_path, total_steps=10) as logger:
    logger.log_scalars(1, {'loss/train': 1.0})

  data = stats_viewer.StatsData(tmp_path)
  first = data.payload()
  second = data.payload()
  assert len(first['runs']) == len(second['runs']) == 1
  # Re-reading must not duplicate points already parsed.
  assert len(second['runs'][0]['scalars']['loss/train']) == 1
