#!/usr/bin/env python3
"""Interactive viewer for training stats files -- a small local TensorBoard.

Point it at a directory; it finds every `stats.jsonl` underneath, serves a page
of charts for whatever metrics those files contain, and shows the current
mixture statistics per source.

  python stats_viewer.py ./checkpoints
  python stats_viewer.py . --port 8080

The page polls while training runs, so it can be left open. Nothing outside the
standard library is needed: files are parsed incrementally here and the charts
are drawn in the browser.
"""
import argparse
import hashlib
import json
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

from lib import stats_logger

# Directories that never contain runs but can be large; skipping them keeps the
# scan of a project root fast.
SKIP_DIRS = {'.git', '__pycache__', 'node_modules', 'venv', 'torchenv',
             '.venv', '.ipynb_checkpoints'}

TEMPLATE_PATH = Path(__file__).parent / 'lib' / 'stats_viewer.html'


def find_stats_files(root):
  """Find stats files under `root`, which may itself be a file.

  Returns:
    List of (name, path) pairs sorted by name, where name identifies the run in
    the UI -- the path relative to root, or the file's own directory name when
    the run sits directly in root.
  """
  root = Path(root)
  if root.is_file():
    return [(root.parent.name or root.name, root)]

  found = []
  for path in sorted(root.rglob(stats_logger.STATS_FILENAME)):
    if any(part in SKIP_DIRS for part in path.relative_to(root).parts):
      continue
    relative = path.parent.relative_to(root)
    name = str(relative) if str(relative) != '.' else (root.resolve().name or '.')
    found.append((name, path))
  return sorted(found)


class RunReader:
  """Incrementally parses one stats file, keeping earlier work.

  The file is appended to while training runs, so each poll only parses the
  bytes added since the last one. A partial final line (a write caught
  mid-flight) is left unparsed and picked up on the next read.

  Parsing is what is saved, not reading: every poll re-reads the bytes it has
  already consumed and checks they still hash to the same thing. Cheap at these
  sizes, and it is what lets the reader notice a file that was rewritten
  underneath it rather than appended to -- a truncation, a replacement, or a
  repair pass -- instead of stitching a summary out of two different versions.
  """

  def __init__(self, path):
    self.path = Path(path)
    self._reset()

  def _reset(self):
    """Drop everything parsed so far and start the file again."""
    self._offset = 0
    self._pending = b''
    self._digest = hashlib.blake2b()
    self._run = {
      'total_steps': None,
      'start_step': 0,
      'config': {},
      'scalars': {},
      'sources': [],
      'checkpoints': [],
      'next_checkpoint': None,
    }

  def read(self):
    """Parse any newly appended records and return the run summary."""
    try:
      with open(self.path, 'rb') as f:
        consumed = f.read(self._offset)
        chunk = f.read()
    except OSError:
      return self._run

    if (len(consumed) < self._offset
        or hashlib.blake2b(consumed).digest() != self._digest.digest()):
      # The bytes already parsed are not the bytes on disk any more, so the
      # whole file has to be read again from the start.
      self._reset()
      chunk = consumed + chunk

    if chunk:
      self._offset += len(chunk)
      self._digest.update(chunk)
      chunk = self._pending + chunk
      lines = chunk.split(b'\n')
      # The trailing element is whatever follows the last newline: either empty
      # or an incomplete record still being written.
      self._pending = lines.pop()
      for line in lines:
        record = self._parse(line)
        if record is not None:
          stats_logger.merge_record(self._run, record)

    return self._run

  @staticmethod
  def _parse(line):
    line = line.strip()
    if not line:
      return None
    try:
      record = json.loads(line.decode('utf-8'))
    except (json.JSONDecodeError, UnicodeDecodeError):
      return None
    return record if isinstance(record, dict) else None


class StatsData:
  """Tracks the runs under a root directory across polls."""

  def __init__(self, root):
    self.root = Path(root)
    self._readers = {}

  def payload(self):
    """Build the JSON payload the page renders from."""
    runs = []
    for name, path in find_stats_files(self.root):
      key = str(path)
      reader = self._readers.get(key)
      if reader is None:
        reader = self._readers[key] = RunReader(path)
      run = reader.read()
      try:
        mtime = path.stat().st_mtime
      except OSError:
        mtime = None
      runs.append({
        'name': name,
        'path': str(path),
        'updated': mtime,
        'total_steps': run['total_steps'],
        'start_step': run['start_step'],
        'config': run['config'],
        'scalars': run['scalars'],
        'sources': run['sources'],
        'checkpoints': run['checkpoints'],
        'next_checkpoint': run['next_checkpoint'],
      })
    return {'root': str(self.root.resolve()), 'runs': runs}


def make_handler(data, template_path):
  """Build a request handler bound to a StatsData instance."""

  class Handler(BaseHTTPRequestHandler):
    protocol_version = 'HTTP/1.1'

    def do_GET(self):
      route = urlparse(self.path).path
      if route in ('/', '/index.html'):
        self._send(template_path.read_bytes(), 'text/html; charset=utf-8')
      elif route == '/api/data':
        body = json.dumps(data.payload()).encode('utf-8')
        self._send(body, 'application/json')
      else:
        self.send_error(404, 'Not found')

    def _send(self, body, content_type):
      self.send_response(200)
      self.send_header('Content-Type', content_type)
      self.send_header('Content-Length', str(len(body)))
      # The page polls the same URLs repeatedly; a cached response would show
      # stale training state.
      self.send_header('Cache-Control', 'no-store')
      self.end_headers()
      self.wfile.write(body)

    def log_message(self, fmt, *args):
      """Silence the per-request log; polling would flood the console."""

  return Handler


def main():
  parser = argparse.ArgumentParser(
    description='Serve an interactive view of training stats files')
  parser.add_argument('logdir', nargs='?', default='.',
                      help='Directory to scan for stats.jsonl files, or a stats '
                           'file itself (default: current directory)')
  parser.add_argument('--port', type=int, default=6007,
                      help='Port to serve on (default: 6007)')
  parser.add_argument('--host', type=str, default='127.0.0.1',
                      help='Host to bind (default: 127.0.0.1)')
  parser.add_argument('--open', action='store_true',
                      help='Open the page in a browser on startup')
  args = parser.parse_args()

  root = Path(args.logdir)
  if not root.exists():
    raise SystemExit(f"Not found: {root}")

  found = find_stats_files(root)
  if not found:
    print(f"Warning: no {stats_logger.STATS_FILENAME} found under {root}")
    print("The page will pick runs up as soon as they appear.")
  else:
    print(f"Found {len(found)} run(s) under {root}:")
    for name, path in found:
      print(f"  {name}  ({path})")

  data = StatsData(root)
  server = ThreadingHTTPServer((args.host, args.port),
                               make_handler(data, TEMPLATE_PATH))
  url = f"http://{args.host}:{args.port}/"
  print(f"\nServing at {url}  (Ctrl-C to stop)")
  if args.open:
    webbrowser.open(url)

  try:
    server.serve_forever()
  except KeyboardInterrupt:
    print("\nStopped")
  finally:
    server.server_close()


if __name__ == '__main__':
  main()
