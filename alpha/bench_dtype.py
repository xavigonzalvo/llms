"""Benchmark float32 vs bfloat16 training steps for the real model config.

Measures the actual jitted train_step used by trainer.py, so the number is the
one that shows up in the training loop -- not a synthetic matmul. Reports
ms/step, tokens/s, effective TFLOPS and peak device memory for each dtype.

Also useful for finding the micro-batch ceiling: raise --batch-size until a
dtype reports FAILED with an OOM.

  source venv/bin/activate
  python bench_dtype.py --batch-size 10 --accum 4
"""
import argparse
import json
import subprocess
import sys
import time

import jax
import jax.numpy as jnp
import optax

import trainer
from lib import model, model_configs


def bench(dtype, batch_size, accum, steps, model_name):
  config = model_configs.get_config(model_name, dtype=dtype)
  seq_len = config['context_length']
  gpt_model = model.GPTModel(config)
  optimizer = optax.adamw(1e-4, b2=0.95, eps=1e-8)
  state, buffers = trainer.create_train_state(
    jax.random.PRNGKey(0), gpt_model, config, optimizer)
  train_step = trainer.create_train_step(gpt_model, accum)

  shape = (accum, batch_size, seq_len)
  inputs = jax.random.randint(jax.random.PRNGKey(1), shape, 0,
                              config['vocab_size'], dtype=jnp.int32)
  targets = jax.random.randint(jax.random.PRNGKey(2), shape, 0,
                               config['vocab_size'], dtype=jnp.int32)
  rng = jax.random.PRNGKey(3)

  # Compile + warm up. donate_argnums means state is consumed, so thread it.
  compile_start = time.perf_counter()
  state, loss = train_step(state, buffers, inputs, targets, rng)
  jax.block_until_ready(loss)
  compile_s = time.perf_counter() - compile_start
  for _ in range(2):
    state, loss = train_step(state, buffers, inputs, targets, rng)
  jax.block_until_ready(loss)

  times = []
  for _ in range(steps):
    t0 = time.perf_counter()
    state, loss = train_step(state, buffers, inputs, targets, rng)
    jax.block_until_ready(loss)
    times.append(time.perf_counter() - t0)

  times.sort()
  median = times[len(times) // 2]
  tokens = accum * batch_size * seq_len
  # 6N FLOPs/token for fwd+bwd, N = params that see every token.
  n_params = sum(x.size for x in jax.tree.leaves(state.params))
  peak = None
  try:
    stats = jax.devices()[0].memory_stats()
    peak = stats.get('peak_bytes_in_use')
  except Exception:
    pass
  return {
    'dtype': dtype,
    'median_ms': median * 1000,
    'best_ms': times[0] * 1000,
    'tokens_per_s': tokens / median,
    'tflops': 6 * n_params * tokens / median / 1e12,
    'compile_s': compile_s,
    'peak_gb': peak / 1e9 if peak else None,
    'loss': float(loss),
  }


def main():
  p = argparse.ArgumentParser()
  p.add_argument('--batch-size', type=int, default=10)
  p.add_argument('--accum', type=int, default=4)
  p.add_argument('--steps', type=int, default=10)
  p.add_argument('--model-name', default='gpt-124m-short-context')
  p.add_argument('--single', default=None,
                 help='Internal: benchmark one dtype and print JSON. Each dtype '
                      'runs in its own process so peak memory is measured '
                      'independently.')
  args = p.parse_args()

  # peak_bytes_in_use is a process-wide high-water mark with no reset, so two
  # dtypes benchmarked in one process both report the larger one's peak. An
  # OOM would leak across runs the same way. Hence one subprocess per dtype.
  if args.single:
    print(json.dumps(bench(args.single, args.batch_size, args.accum,
                           args.steps, args.model_name)))
    return

  print(f'backend: {jax.default_backend()}  devices: {jax.devices()}')
  if jax.default_backend() != 'gpu':
    print('WARNING: not running on GPU -- these numbers say nothing about the 4090.')
  print(f'batch {args.batch_size} x accum {args.accum} '
        f'= {args.batch_size * args.accum} sequences/step\n')

  results = []
  for dtype in ('float32', 'bfloat16'):
    proc = subprocess.run(
      [sys.executable, __file__, '--single', dtype,
       '--batch-size', str(args.batch_size), '--accum', str(args.accum),
       '--steps', str(args.steps), '--model-name', args.model_name],
      capture_output=True, text=True)
    line = next((l for l in proc.stdout.splitlines() if l.startswith('{')), None)
    if line is None:  # OOM is a legitimate outcome worth reporting
      tail = (proc.stderr.strip().splitlines() or ['no output'])[-1]
      print(f'{dtype:>9}: FAILED -- {tail[:200]}')
      continue
    r = json.loads(line)
    results.append(r)
    peak = f"{r['peak_gb']:.2f} GB" if r['peak_gb'] else 'n/a'
    print(f"{r['dtype']:>9}: {r['median_ms']:7.1f} ms/step  "
          f"{r['tokens_per_s']:9,.0f} tok/s  {r['tflops']:6.1f} TFLOPS  "
          f"peak {peak}  compile {r['compile_s']:.1f}s  loss {r['loss']:.4f}")

  if len(results) == 2:
    f32, b16 = results
    print(f'\nspeedup: {f32["median_ms"] / b16["median_ms"]:.2f}x')
    if f32['peak_gb'] and b16['peak_gb']:
      print(f'memory:  {b16["peak_gb"] / f32["peak_gb"]:.2f}x '
            f'({f32["peak_gb"]:.2f} -> {b16["peak_gb"]:.2f} GB)')
    print(f'loss agreement: {abs(f32["loss"] - b16["loss"]) / f32["loss"]:.2e} relative')


if __name__ == '__main__':
  main()
