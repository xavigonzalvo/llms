"""Append-only training statistics log.

The trainer already prints metrics and (optionally) writes TensorBoard events.
This module adds a third, deliberately dumb sink: one JSON object per line in a
single file. It exists so that a run can be inspected -- live, while it is still
training -- without a TensorBoard install and without unpickling checkpoints,
and so that the mixture statistics (which TensorBoard has no good shape for)
are recorded over time rather than only printed.

The format is JSON Lines. Every record has a "type" and a "wall_time":

  {"type": "run",     "wall_time": t, "total_steps": N, "start_step": S,
   "config": {...}, "carried": {"sources": {...}, "batches": N} | null}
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
Its "carried" field records the cumulative totals the resumed run picked its
counters up from, which is what read_resume_state needs to add up the segments
of a restarted run without counting the same tokens twice.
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
    carried: Totals this run started its counters from, as returned by
      read_resume_state. Recording them is what lets a later resume tell the
      part of a 'sources' record that this run trained from the part it
      inherited, instead of adding the inherited part in twice.
  """

  def __init__(self, path, total_steps=None, start_step=0, config=None,
               carried=None):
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
      'carried': _jsonable(carried) if carried else None,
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


# Per-source keys that count something cumulative, and so can be added across
# the segments of a restarted run. Everything else a source record carries is
# a ratio (actual_weight, target_weight) or a snapshot (buffer_size, epoch),
# and is taken from the most recent segment instead. trained_tokens belongs
# here even though get_stats() derives it: it is a fixed multiple of a counter,
# so summing increments gives the same answer as recomputing from the total.
_CUMULATIVE_SOURCE_KEYS = frozenset((
  # MixtureDataset
  'docs_read', 'docs_skipped', 'tokens_read', 'sequences_generated',
  'trained_tokens',
  # SFTMixtureDataset
  'examples_used', 'examples_skipped', 'examples_dropped',
  'prompt_tokens', 'response_tokens',
))


def read_resume_state(path, start_step=None):
  """Mixture usage counters a resumed run should carry over from earlier ones.

  Resuming rebuilds the data iterator from scratch, so without this its tallies
  drop back to zero at the resume point and the run looks like it has trained
  on a fraction of the data it has actually seen.

  A file holds one segment per 'run' record, and the totals are the sum of what
  each segment contributed rather than the last value written: a run that
  started its counters at zero -- every run before this existed -- contributes
  its whole last record, while one that continued from earlier totals declares
  them in its 'run' record and contributes only what it added on top. Reading
  it this way both continues a healthy file and repairs one whose counters
  already dropped back to zero part-way through. Records past `start_step` are
  ignored: they describe steps the resumed run is about to redo.

  The result undercounts by whatever a segment trained after its last record --
  a killed run stops between two log points -- which is at most one logging
  period per interruption.

  Args:
    path: Stats JSONL file, or a directory holding one. A missing file is not
      an error: a fresh run simply has nothing to continue from.
    start_step: Step training resumes at. None accepts every record.

  Returns:
    Dict with 'sources' (per-source statistics shaped like the ones passed to
    log_sources, empty when the file holds none) and 'batches' (int).
  """
  path = Path(path)
  if path.is_dir() or path.suffix == '':
    path = path / STATS_FILENAME

  totals = {'sources': {}, 'batches': 0}
  if not path.exists():
    return totals

  empty = {'sources': {}, 'batches': 0}
  # Last source record of the segment being read (None until it logs one), and
  # the totals that segment inherited when it started.
  last = None
  carried = empty

  def close_segment():
    """Fold the segment just read into the running totals."""
    nonlocal last, carried
    if last is not None:
      for name, stats in last['sources'].items():
        if not isinstance(stats, dict):
          continue
        running = totals['sources'].setdefault(name, {})
        inherited = carried['sources'].get(name) or {}
        for key, value in stats.items():
          if (key in _CUMULATIVE_SOURCE_KEYS and not isinstance(value, bool)
              and isinstance(value, (int, float))):
            added = value - (inherited.get(key) or 0)
            running[key] = running.get(key, 0) + max(added, 0)
          else:
            # Ratios and snapshots: the newest reading wins.
            running[key] = value
      totals['batches'] += max(last['batches'] - carried['batches'], 0)
    last = None
    carried = empty

  with open(path, 'r', encoding='utf-8') as f:
    for line in f:
      record = _parse_line(line)
      if record is None:
        continue
      kind = record.get('type')
      if kind == 'run':
        close_segment()
        inherited = record.get('carried')
        if isinstance(inherited, dict):
          carried = {
            'sources': inherited.get('sources') or {},
            'batches': inherited.get('batches') or 0,
          }
        continue
      if kind != 'sources':
        continue
      step = record.get('step')
      if (start_step is not None and isinstance(step, (int, float))
          and not isinstance(step, bool) and step > start_step):
        continue
      sources = record.get('sources')
      if not isinstance(sources, dict):
        continue
      batches = record.get('batches')
      last = {
        'sources': sources,
        'batches': int(batches) if isinstance(batches, (int, float)) else 0,
      }
  close_segment()

  return totals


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
