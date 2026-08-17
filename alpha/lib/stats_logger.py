"""Append-only training statistics log.

The trainer already prints metrics and (optionally) writes TensorBoard events.
This module adds a third, deliberately dumb sink: one JSON object per line in a
single file. It exists so that a run can be inspected -- live, while it is still
training -- without a TensorBoard install and without unpickling checkpoints,
and so that the mixture statistics (which TensorBoard has no good shape for)
are recorded over time rather than only printed.

The format is JSON Lines. Every record has a "type" and a "wall_time":

  {"type": "run",     "wall_time": t, "total_steps": N, "start_step": S,
   "config": {...}}
  {"type": "scalars", "wall_time": t, "step": N, "values": {name: number}}
  {"type": "sources", "wall_time": t, "step": N, "batches": N,
   "sources": {name: {...}}}
  {"type": "checkpoint", "wall_time": t, "step": N | null, "path": "...",
   "next_step": N | null}

The checkpoint record carries the step of a checkpoint that was just written
(null when the record only announces the schedule at startup) and the step the
next one is due at, which the trainer computes because only it knows how the
checkpoint and evaluation periods interact.

Appending rather than rewriting is what makes the file safe to tail: a reader
can parse whatever complete lines exist and come back later for the rest. It
also means resuming a run appends a second "run" record to the same file
instead of truncating the history -- readers treat the last one as current.
"""
import json
import time
from pathlib import Path

# Name used when a directory is given instead of a file. The viewer looks for
# this name when scanning a directory tree for runs.
STATS_FILENAME = 'stats.jsonl'


def _jsonable(value):
  """Convert numpy/JAX scalars and containers into plain JSON types.

  Metric values arrive as jnp/np scalars often enough that converting here is
  cheaper than making every call site remember to cast.
  """
  if isinstance(value, dict):
    return {str(k): _jsonable(v) for k, v in value.items()}
  if isinstance(value, (list, tuple)):
    return [_jsonable(v) for v in value]
  if isinstance(value, (str, bool)) or value is None:
    return value
  if isinstance(value, int):
    return value
  if isinstance(value, float):
    return value
  # numpy / jax scalars and 0-d arrays.
  item = getattr(value, 'item', None)
  if callable(item):
    try:
      return _jsonable(item())
    except (TypeError, ValueError):
      pass
  if isinstance(value, Path):
    return str(value)
  return str(value)


class StatsLogger:
  """Writes training statistics as JSON Lines to a single file.

  Args:
    path: File to append to, or a directory (then `stats.jsonl` inside it).
    total_steps: Total steps this run is configured to reach. The viewer needs
      it to show progress, and nothing else in the file implies it.
    start_step: Step training started from (non-zero when resuming).
    config: Run configuration, stored verbatim for reference in the viewer.
  """

  def __init__(self, path, total_steps=None, start_step=0, config=None):
    path = Path(path)
    if path.is_dir() or path.suffix == '':
      path = path / STATS_FILENAME
    path.parent.mkdir(parents=True, exist_ok=True)

    self.path = path
    # Line buffering keeps a tailing reader at most one record behind without
    # an explicit flush after every write.
    self._file = open(path, 'a', buffering=1, encoding='utf-8')
    self._write({
      'type': 'run',
      'total_steps': total_steps,
      'start_step': start_step,
      'config': _jsonable(config or {}),
    })

  def _write(self, record):
    if self._file is None:
      raise ValueError('StatsLogger is closed')
    record['wall_time'] = time.time()
    self._file.write(json.dumps(record) + '\n')

  def log_scalars(self, step, values):
    """Record named scalar metrics at a step.

    Args:
      step: Training step the values were measured at.
      values: Mapping of metric name to number. Names may use '/' to group
        related metrics, e.g. 'loss/train' -- the viewer groups on the prefix.
    """
    self._write({
      'type': 'scalars',
      'step': int(step),
      'values': {str(k): _jsonable(v) for k, v in values.items()},
    })

  def log_sources(self, step, sources, batches=None):
    """Record per-source mixture statistics at a step.

    Args:
      step: Training step the statistics were sampled at.
      sources: Mapping of source name to its stats, as returned by
        MixtureDataset.get_stats().
      batches: Total batches generated so far, if known.
    """
    self._write({
      'type': 'sources',
      'step': int(step),
      'batches': None if batches is None else int(batches),
      'sources': _jsonable(sources),
    })

  def log_checkpoint(self, step=None, path=None, next_step=None):
    """Record a checkpoint write and when the next one is due.

    Args:
      step: Step the checkpoint was written at, or None when the record only
        announces the schedule (at startup, before anything is saved).
      path: File the checkpoint was written to, if known.
      next_step: Step the next checkpoint is expected at, or None when no
        further checkpoint is scheduled.
    """
    self._write({
      'type': 'checkpoint',
      'step': None if step is None else int(step),
      'path': None if path is None else str(path),
      'next_step': None if next_step is None else int(next_step),
    })

  def close(self):
    if self._file is not None:
      self._file.close()
      self._file = None

  def __enter__(self):
    return self

  def __exit__(self, *exc_info):
    self.close()


def read_stats(path):
  """Parse a stats file into a run summary.

  Malformed trailing lines are ignored rather than fatal: the file is read
  while it is being appended to, so the last line can legitimately be a partial
  write.

  Args:
    path: Path to a stats JSONL file.

  Returns:
    Dict with 'total_steps', 'start_step', 'config', 'scalars' (mapping metric
    name to a list of [step, wall_time, value]), 'sources' (list of source
    records in file order), 'checkpoints' (list of checkpoints written, in file
    order) and 'next_checkpoint' (step the next one is due at, if any).
  """
  run = {
    'total_steps': None,
    'start_step': 0,
    'config': {},
    'scalars': {},
    'sources': [],
    'checkpoints': [],
    'next_checkpoint': None,
  }
  with open(path, 'r', encoding='utf-8') as f:
    for line in f:
      record = _parse_line(line)
      if record is not None:
        merge_record(run, record)
  return run


def _parse_line(line):
  """Parse one JSONL line, returning None if it is blank or incomplete."""
  line = line.strip()
  if not line:
    return None
  try:
    record = json.loads(line)
  except json.JSONDecodeError:
    return None
  return record if isinstance(record, dict) else None


def merge_record(run, record):
  """Fold a single parsed record into a run summary in place."""
  kind = record.get('type')
  wall_time = record.get('wall_time')

  if kind == 'run':
    # A resumed run appends a second header; the newest one describes the
    # schedule the remaining steps are running under.
    if record.get('total_steps') is not None:
      run['total_steps'] = record['total_steps']
    run['start_step'] = record.get('start_step', 0)
    run['config'] = record.get('config', {})
  elif kind == 'scalars':
    step = record.get('step')
    for name, value in (record.get('values') or {}).items():
      if isinstance(value, (int, float)) and not isinstance(value, bool):
        run['scalars'].setdefault(name, []).append([step, wall_time, value])
  elif kind == 'checkpoint':
    # The newest record wins: a schedule announced at startup is superseded by
    # the one written alongside each save, and a null clears it once the run
    # has no further checkpoint coming.
    run['next_checkpoint'] = record.get('next_step')
    if record.get('step') is not None:
      run['checkpoints'].append({
        'step': record['step'],
        'wall_time': wall_time,
        'path': record.get('path'),
      })
  elif kind == 'sources':
    run['sources'].append({
      'step': record.get('step'),
      'wall_time': wall_time,
      'batches': record.get('batches'),
      'sources': record.get('sources') or {},
    })
