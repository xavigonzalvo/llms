"""Tests for mixture-of-datasets utilities.

These tests never touch the network. Instead of calling load_dataset(), they
patch it to return in-memory HuggingFace IterableDatasets built from local
lists. That keeps the real streaming semantics under test -- shuffle(),
set_epoch() and shard ordering all behave exactly as they do against the hub --
while the data itself is a handful of synthetic documents.
"""

import contextlib
import json
import re
import signal

import numpy as np
import pytest
from datasets import Dataset

from lib import data_utils_mixture
from lib.data_utils_mixture import MixtureDataset, MixtureDatasetConfig
from lib import stats_logger
from lib.stats_logger import StatsLogger, read_stats
from lib.tokenizer import get_tokenizer


def make_iterable(texts, field="text", num_shards=1):
  """Build an in-memory IterableDataset that mimics a streamed hub dataset."""
  texts = list(texts)
  if not texts:
    # An empty table cannot be sharded, so derive the empty stream from a
    # non-empty one to keep a real IterableDataset rather than a stub.
    return make_iterable(["placeholder"], field=field).take(0)
  return Dataset.from_dict({field: texts}).to_iterable_dataset(
    num_shards=num_shards)


def write_config(tmp_path, sources):
  """Write a mixture config JSON file and return its path."""
  path = tmp_path / "mixture.json"
  path.write_text(json.dumps({"sources": sources}))
  return str(path)


def source(name, weight=1.0, text_field="text", dataset=None, split="train",
           config_name=None):
  """Build one source entry for a mixture config."""
  entry = {
    "name": name,
    "dataset": dataset if dataset is not None else f"fake/{name}",
    "split": split,
    "text_field": text_field,
    "weight": weight,
  }
  if config_name is not None:
    entry["config_name"] = config_name
  return entry


@pytest.fixture
def tokenizer():
  """Create a tokenizer for testing."""
  return get_tokenizer()


@pytest.fixture
def fake_hub(monkeypatch):
  """Patch load_dataset and the config listing so no network call is made.

  Yields a dict mapping dataset name -> IterableDataset. Tests register the
  datasets they need; requesting an unregistered name fails loudly rather than
  silently falling through to the real hub.

  The dict carries a `configs` attribute mapping dataset name -> the config
  names the hub would report. Datasets left out of it look single-config, which
  is what most tests want.
  """
  class Registry(dict):
    """Dataset registry that also records each dataset's hub config names."""

  registry = Registry()
  registry.configs = {}

  def fake_load_dataset(path, *args, **kwargs):
    assert kwargs.get("streaming") is True, "sources must be loaded streaming"
    if path not in registry:
      raise AssertionError(f"test requested unregistered dataset: {path}")
    return registry[path]

  def fake_get_dataset_config_names(path, *args, **kwargs):
    if path not in registry:
      raise AssertionError(f"test requested unregistered dataset: {path}")
    return registry.configs.get(path, ["default"])

  monkeypatch.setattr(data_utils_mixture, "load_dataset", fake_load_dataset)
  monkeypatch.setattr(data_utils_mixture, "get_dataset_config_names",
                      fake_get_dataset_config_names)
  return registry


@pytest.fixture
def build(tmp_path, tokenizer, fake_hub):
  """Return a factory that builds a MixtureDataset over synthetic sources.

  Each entry in `sources` is (name, weight, list_of_texts).
  """
  def _build(sources, max_length=32, batch_size=4, stride=None,
             seed=0, shuffle_buffer_size=0, text_field="text", num_shards=1,
             **holdout_kwargs):
    entries = []
    for name, weight, texts in sources:
      entry = source(name, weight=weight, text_field=text_field)
      fake_hub[entry["dataset"]] = make_iterable(
        texts, field=text_field, num_shards=num_shards)
      entries.append(entry)

    config = MixtureDatasetConfig(write_config(tmp_path, entries))
    return MixtureDataset(
      config=config,
      tokenizer=tokenizer,
      max_length=max_length,
      batch_size=batch_size,
      stride=max_length if stride is None else stride,
      seed=seed,
      shuffle_buffer_size=shuffle_buffer_size,
      **holdout_kwargs,
    )
  return _build


def docs(n, word="alpha", repeat=200):
  """Build n distinct documents, each long enough to fill several sequences."""
  return [f"{word} document {i}. " + (f"{word} " * repeat) for i in range(n)]


def tagged_docs(n, prefix="zq", repeat=200):
  """Build n documents, each filled with a marker unique to that document.

  Repeating the marker means any window cut from the document still names it,
  which is how the holdout tests below tell which documents a mixture read.
  """
  return [f"{prefix}{i} " * repeat for i in range(n)]


def markers_in(tokenizer, rows):
  """Collect the document markers visible in a batch of token rows."""
  found = set()
  for row in rows:
    text = tokenizer.decode(np.asarray(row).tolist())
    found.update(re.findall(r"\b[a-z]{2}\d+\b", text))
  return found


def take(dataset, n):
  """Collect n batches as numpy arrays."""
  it = iter(dataset)
  return [tuple(np.asarray(x) for x in next(it)) for _ in range(n)]


@contextlib.contextmanager
def time_limit(seconds=20):
  """Fail rather than hang if the code under test loops forever.

  The failure-mode tests below exist because an unusable source used to spin
  at zero throughput instead of raising. Without a bound, regressing that
  would hang the whole suite rather than failing one test.
  """
  if not hasattr(signal, "SIGALRM"):  # pragma: no cover - non-Unix
    yield
    return

  def on_timeout(signum, frame):
    raise AssertionError(
      f"timed out after {seconds}s: the source is looping instead of raising")

  previous = signal.signal(signal.SIGALRM, on_timeout)
  signal.setitimer(signal.ITIMER_REAL, seconds)
  try:
    yield
  finally:
    signal.setitimer(signal.ITIMER_REAL, 0)
    signal.signal(signal.SIGALRM, previous)


class TestMixtureDatasetConfig:
  """Tests for config loading and validation."""

  def test_weights_are_normalized(self, tmp_path):
    """Weights that do not sum to 1 are rescaled, preserving their ratio."""
    path = write_config(tmp_path, [source("a", 0.3), source("b", 0.2)])
    config = MixtureDatasetConfig(path)

    assert config.get_weights() == pytest.approx([0.6, 0.4])
    assert sum(config.get_weights()) == pytest.approx(1.0)

  def test_weights_default_to_uniform(self, tmp_path):
    """Sources without an explicit weight are weighted equally."""
    a, b = source("a"), source("b")
    del a["weight"], b["weight"]
    config = MixtureDatasetConfig(write_config(tmp_path, [a, b]))

    assert config.get_weights() == pytest.approx([0.5, 0.5])

  def test_text_field_defaults_to_text(self, tmp_path):
    """A source may omit text_field."""
    entry = source("a")
    del entry["text_field"]
    config = MixtureDatasetConfig(write_config(tmp_path, [entry]))

    assert config.sources[0]["text_field"] == "text"

  @pytest.mark.parametrize("missing", ["name", "dataset", "split"])
  def test_missing_required_field_raises(self, tmp_path, missing):
    """Every source must name a dataset and split."""
    entry = source("a")
    del entry[missing]

    with pytest.raises(ValueError, match=missing):
      MixtureDatasetConfig(write_config(tmp_path, [entry]))

  def test_empty_sources_raises(self, tmp_path):
    """A config with no sources is rejected."""
    with pytest.raises(ValueError, match="at least one source"):
      MixtureDatasetConfig(write_config(tmp_path, []))

  def test_missing_file_raises(self, tmp_path):
    """A nonexistent config path is reported clearly."""
    with pytest.raises(FileNotFoundError):
      MixtureDatasetConfig(str(tmp_path / "nope.json"))


class TestConfigNameCheck:
  """Tests that a source names the hub config it intends to stream.

  A dataset like wikimedia/wikipedia is hundreds of per-language dumps, so
  naming only the dataset does not describe what a run trained on. These check
  that the ambiguity is refused up front rather than resolved silently.
  """

  @pytest.fixture
  def hub(self, fake_hub):
    """A multi-config dataset and a single-config one, both registered."""
    fake_hub["fake/multi"] = make_iterable(["doc"])
    fake_hub.configs["fake/multi"] = [
      "default", "CC-MAIN-2024-10", "CC-MAIN-2025-05", "sample-10BT"]
    fake_hub["fake/single"] = make_iterable(["doc"])
    return fake_hub

  def build(self, tmp_path, **kwargs):
    """Load a one-source config over the given dataset."""
    return MixtureDatasetConfig(write_config(tmp_path, [source("a", **kwargs)]))

  def test_multi_config_dataset_requires_config_name(self, tmp_path, hub):
    """Omitting config_name on an ambiguous dataset is an error, not a guess."""
    with pytest.raises(ValueError, match="must set 'config_name'"):
      self.build(tmp_path, dataset="fake/multi")

  def test_error_lists_the_available_configs(self, tmp_path, hub):
    """The error says what could have been chosen."""
    with pytest.raises(ValueError) as excinfo:
      self.build(tmp_path, dataset="fake/multi")

    assert "CC-MAIN-2024-10" in str(excinfo.value)

  def test_unknown_config_name_raises(self, tmp_path, hub):
    """A config the dataset does not publish is caught before streaming."""
    with pytest.raises(ValueError, match="does not publish"):
      self.build(tmp_path, dataset="fake/multi", config_name="CC-MAIN-1999-01")

  def test_typo_error_lists_similar_configs_first(self, tmp_path, hub):
    """A mistyped snapshot is shown next to the real snapshots."""
    with pytest.raises(ValueError) as excinfo:
      self.build(tmp_path, dataset="fake/multi", config_name="CC-MAIN-1999-01")

    message = str(excinfo.value)
    assert message.index("CC-MAIN-2024-10") < message.index("sample-10BT")

  def test_valid_config_name_is_accepted(self, tmp_path, hub):
    """A published config passes and is recorded on the source."""
    config = self.build(tmp_path, dataset="fake/multi",
                        config_name="CC-MAIN-2024-10")

    assert config.sources[0]["config_name"] == "CC-MAIN-2024-10"

  def test_single_config_dataset_needs_no_config_name(self, tmp_path, hub):
    """Only ambiguous datasets are required to name a config."""
    config = self.build(tmp_path, dataset="fake/single")

    assert config.sources[0]["config_name"] is None

  def test_config_name_reaches_load_dataset(self, tmp_path, tokenizer, hub):
    """The verified config is what gets streamed."""
    seen = {}
    original = data_utils_mixture.load_dataset

    def spy(path, *args, **kwargs):
      seen[path] = kwargs.get("name")
      return original(path, *args, **kwargs)

    data_utils_mixture.load_dataset = spy
    try:
      entry = source("a", dataset="fake/multi", config_name="sample-10BT")
      MixtureDataset(
        config=MixtureDatasetConfig(write_config(tmp_path, [entry])),
        tokenizer=tokenizer, max_length=8, batch_size=1, stride=8)
    finally:
      data_utils_mixture.load_dataset = original

    assert seen["fake/multi"] == "sample-10BT"

  def test_unreachable_hub_warns_but_does_not_block(self, tmp_path, hub,
                                                    monkeypatch, capsys):
    """A check that cannot run must not be what stops a training run."""
    def offline(path, *args, **kwargs):
      raise ConnectionError("no route to host")

    monkeypatch.setattr(data_utils_mixture, "get_dataset_config_names", offline)
    config = self.build(tmp_path, dataset="fake/multi",
                        config_name="CC-MAIN-2024-10")

    assert config.sources[0]["config_name"] == "CC-MAIN-2024-10"
    assert "unverified" in capsys.readouterr().out

  def test_local_source_skips_the_check(self, tmp_path, fake_hub):
    """dataset='local' reads a bundled file, so the hub is never consulted."""
    config = self.build(tmp_path, dataset="local")

    assert config.sources[0]["config_name"] is None

  def test_printed_config_states_the_config_name(self, tmp_path, hub, capsys):
    """The run's log records the exact subset each source streams."""
    self.build(tmp_path, dataset="fake/multi", config_name="CC-MAIN-2024-10")

    assert "Config: CC-MAIN-2024-10" in capsys.readouterr().out


class TestBatchGeneration:
  """Tests for the shape and content of generated batches."""

  def test_batch_shape_is_static(self, build):
    """Every batch has identical shape, so the jitted step never recompiles.

    Sources here are deliberately small enough to be exhausted and restarted
    many times over; a restart must not produce a short batch.
    """
    dataset = build([("a", 1.0, docs(3, repeat=20))],
                    max_length=32, batch_size=4)

    shapes = {b[0].shape for b in take(dataset, 40)}
    assert shapes == {(4, 32)}

  def test_dtype_is_int32(self, build):
    """Token ids are int32."""
    inputs, targets = take(build([("a", 1.0, docs(4))]), 1)[0]

    assert inputs.dtype == np.int32
    assert targets.dtype == np.int32

  def test_targets_are_inputs_shifted_by_one(self, build):
    """targets[i] must be the next-token prediction for inputs[i]."""
    inputs, targets = take(build([("a", 1.0, docs(4))]), 1)[0]

    for row_in, row_target in zip(inputs, targets):
      np.testing.assert_array_equal(row_in[1:], row_target[:-1])

  def test_documents_are_separated_by_eot(self, build, tokenizer):
    """Concatenated documents carry an end-of-text boundary between them."""
    eot = tokenizer.encode("<|endoftext|>",
                           allowed_special={"<|endoftext|>"})[0]
    # Short documents mean several boundaries land inside each sequence.
    dataset = build([("a", 1.0, docs(20, repeat=2))],
                    max_length=32, batch_size=4)

    tokens = np.concatenate([b[0].ravel() for b in take(dataset, 5)])
    assert eot in tokens.tolist()

  def test_same_seed_is_reproducible(self, build):
    """Two datasets with the same seed yield identical batches."""
    first = take(build([("a", 0.5, docs(6, "alpha")),
                        ("b", 0.5, docs(6, "beta"))], seed=7), 10)
    second = take(build([("a", 0.5, docs(6, "alpha")),
                         ("b", 0.5, docs(6, "beta"))], seed=7), 10)

    for (in_a, _), (in_b, _) in zip(first, second):
      np.testing.assert_array_equal(in_a, in_b)

  def test_different_seed_changes_sampling(self, build):
    """A different seed produces a different source ordering."""
    first = take(build([("a", 0.5, docs(6, "alpha")),
                        ("b", 0.5, docs(6, "beta"))], seed=1), 10)
    second = take(build([("a", 0.5, docs(6, "alpha")),
                         ("b", 0.5, docs(6, "beta"))], seed=2), 10)

    assert any(not np.array_equal(a[0], b[0])
               for a, b in zip(first, second))


class TestMixtureWeights:
  """Tests that the realized mixture matches the configured weights."""

  def test_batches_mix_sources(self, build, tokenizer):
    """Sources are sampled per sequence, so a batch is not homogeneous.

    Sampling once per batch also honours the weights on average, so the
    realized-mixture tests cannot tell the two apart. It would however make
    every gradient step see a single domain, which is what this checks.
    """
    dataset = build([("alpha", 0.5, docs(30, "alpha")),
                     ("beta", 0.5, docs(30, "beta"))],
                    max_length=32, batch_size=8, seed=0)

    def origin(row):
      text = tokenizer.decode(row.tolist())
      return "alpha" if "alpha" in text else "beta"

    per_batch = [{origin(row) for row in inputs}
                 for inputs, _ in take(dataset, 20)]

    assert any(len(sources) == 2 for sources in per_batch), (
      "every batch came from a single source: sources look like they are "
      "sampled per batch rather than per sequence")

  def test_realized_mixture_matches_target(self, build):
    """Sequence shares converge on the configured weights.

    Documents differ ten-fold in length between the two sources, which is
    exactly the case where counting documents (or raw tokens read) would give
    a misleading picture of the mixture.
    """
    dataset = build([("wiki", 0.6, docs(40, "wiki", repeat=400)),
                     ("web", 0.4, docs(40, "web", repeat=40))],
                    max_length=32, batch_size=8, seed=0)
    take(dataset, 400)

    stats = dataset.get_stats()
    assert stats["wiki"]["actual_weight"] == pytest.approx(0.6, abs=0.04)
    assert stats["web"]["actual_weight"] == pytest.approx(0.4, abs=0.04)

  def test_single_source_takes_everything(self, build):
    """A lone source accounts for the entire mixture."""
    dataset = build([("only", 1.0, docs(5))])
    take(dataset, 10)

    assert dataset.get_stats()["only"]["actual_weight"] == pytest.approx(1.0)

  def test_zero_weight_source_is_never_sampled(self, build):
    """A source weighted 0 contributes nothing."""
    dataset = build([("used", 1.0, docs(5, "used")),
                     ("unused", 0.0, docs(5, "unused"))])
    take(dataset, 20)

    stats = dataset.get_stats()
    assert stats["unused"]["sequences_generated"] == 0
    assert stats["used"]["actual_weight"] == pytest.approx(1.0)


class TestShuffling:
  """Tests for streaming shuffle and per-epoch reshuffling."""

  def _first_texts(self, dataset, n=6):
    """Read the raw documents a source yields, in order."""
    info = dataset.datasets[0]
    it = iter(info["dataset"])
    return [next(it)["text"][:24] for _ in range(n)]

  def test_shuffle_disabled_preserves_order(self, build):
    """shuffle_buffer_size=0 reads shards in their original order."""
    texts = docs(20)
    dataset = build([("a", 1.0, texts)], shuffle_buffer_size=0, num_shards=4)

    assert self._first_texts(dataset) == [t[:24] for t in texts[:6]]

  def test_shuffle_changes_order(self, build):
    """A nonzero shuffle buffer reorders the stream."""
    texts = docs(20)
    dataset = build([("a", 1.0, texts)], shuffle_buffer_size=10, num_shards=4)

    assert self._first_texts(dataset) != [t[:24] for t in texts[:6]]

  def test_restart_reshuffles_the_stream(self, build):
    """Each pass over a source uses a fresh order rather than replaying it."""
    dataset = build([("a", 1.0, docs(20))],
                    shuffle_buffer_size=10, num_shards=4)
    info = dataset.datasets[0]

    dataset._initialize_iterator(info)
    epoch_0 = [next(info["iterator"])["text"][:24] for _ in range(6)]
    dataset._restart_iterator(info)
    epoch_1 = [next(info["iterator"])["text"][:24] for _ in range(6)]

    assert epoch_0 != epoch_1
    assert info["epoch"] == 1

  def test_sources_do_not_shuffle_in_lockstep(self, build):
    """Per-source seed offsets keep two identical sources decorrelated."""
    texts = docs(20)
    dataset = build([("a", 0.5, texts), ("b", 0.5, texts)],
                    shuffle_buffer_size=10, num_shards=4)

    orders = []
    for info in dataset.datasets:
      it = iter(info["dataset"])
      orders.append([next(it)["text"][:24] for _ in range(6)])

    assert orders[0] != orders[1]


class TestFailureModes:
  """Tests that unusable sources fail loudly instead of hanging.

  Each of these previously spun forever at zero throughput, which is why they
  assert on a raised error rather than merely on a return value.
  """

  def test_empty_split_raises(self, build):
    """A source with no documents is reported, not retried forever."""
    dataset = build([("a", 1.0, [])])

    with time_limit(), pytest.raises(
        RuntimeError, match="without yielding a single token"):
      take(dataset, 1)

  def test_all_blank_documents_raise(self, build):
    """Whitespace-only documents cannot fill a buffer."""
    dataset = build([("a", 1.0, ["   ", "\n", "  \t "])])

    with time_limit(), pytest.raises(
        RuntimeError, match="without yielding a single token"):
      take(dataset, 1)

  def test_null_text_field_raises(self, build):
    """A null text field is reported, not an AttributeError on None.strip()."""
    dataset = build([("a", 1.0, [None, None, None])])

    with time_limit(), pytest.raises(
        RuntimeError, match="without yielding a single token"):
      take(dataset, 1)

  def test_wrong_text_field_names_available_fields(self, monkeypatch, build):
    """A misconfigured text_field says which fields the documents do have."""
    monkeypatch.setattr(MixtureDataset, "MAX_EMPTY_DOCS", 50)
    # Documents store their text under 'content', but the config reads 'text'.
    dataset = build([("a", 1.0, docs(200))], text_field="content")
    dataset.datasets[0]["text_field"] = "text"

    with time_limit(), pytest.raises(
        RuntimeError, match="Check 'text_field'") as excinfo:
      take(dataset, 1)

    assert "'content'" in str(excinfo.value)

  def test_error_names_the_offending_source(self, build):
    """The message identifies which source failed."""
    dataset = build([("healthy", 0.5, docs(5)), ("broken", 0.5, [])])

    with time_limit(), pytest.raises(RuntimeError, match="'broken'"):
      take(dataset, 50)

  def test_healthy_source_survives_many_restarts(self, build):
    """Restarting a small dataset repeatedly is normal and must not raise.

    This is the guard against the failure detection being too eager: three
    tiny documents cannot fill even one batch without several restarts.
    """
    dataset = build([("a", 1.0, docs(3, repeat=5))],
                    max_length=64, batch_size=4)

    with time_limit():
      batches = take(dataset, 30)

    assert len(batches) == 30
    assert dataset.datasets[0]["epoch"] > 0, "expected restarts to occur"


class TestStats:
  """Tests for usage statistics."""

  @pytest.fixture
  def dataset(self, build):
    """A two-source mixture that has generated 50 batches."""
    ds = build([("a", 0.5, docs(20, "alpha")),
                ("b", 0.5, docs(20, "beta"))],
               max_length=32, batch_size=8, seed=3)
    take(ds, 50)
    return ds

  def test_sequences_account_for_every_batch_slot(self, dataset):
    """Per-source sequence counts sum to batches x batch_size exactly."""
    total = sum(s["sequences_generated"]
                for s in dataset.get_stats().values())

    assert dataset.batches_generated == 50
    assert total == 50 * dataset.batch_size

  def test_actual_weights_sum_to_one(self, dataset):
    """Realized shares form a distribution."""
    total = sum(s["actual_weight"] for s in dataset.get_stats().values())

    assert total == pytest.approx(1.0)

  def test_trained_tokens_follow_sequence_count(self, dataset):
    """Trained tokens are sequences x max_length, not raw tokens read."""
    for stats in dataset.get_stats().values():
      assert stats["trained_tokens"] == (
        stats["sequences_generated"] * dataset.max_length)

  def test_target_weight_reflects_config(self, dataset):
    """Stats carry the configured weight for comparison against the actual."""
    for stats in dataset.get_stats().values():
      assert stats["target_weight"] == pytest.approx(0.5)

  def test_print_stats_runs(self, dataset, capsys):
    """print_stats renders without error and reports both shares."""
    dataset.print_stats()

    out = capsys.readouterr().out
    assert "actual vs" in out
    assert "Trained tokens" in out

  def test_stats_before_iteration_are_empty(self, build):
    """Statistics are well defined before any batch is drawn."""
    stats = build([("a", 1.0, docs(4))]).get_stats()

    assert stats["a"]["sequences_generated"] == 0
    assert stats["a"]["actual_weight"] == 0.0


class TestLocalSource:
  """Tests for the built-in local file source."""

  def test_local_source_yields_batches(self, tmp_path, tokenizer, fake_hub):
    """dataset='local' reads the bundled text file and repeats indefinitely."""
    entry = source("verdict", dataset="local")
    config = MixtureDatasetConfig(write_config(tmp_path, [entry]))
    dataset = MixtureDataset(
      config=config, tokenizer=tokenizer, max_length=32,
      batch_size=4, stride=32, seed=0)

    shapes = {b[0].shape for b in take(dataset, 20)}

    assert shapes == {(4, 32)}


class TestHoldoutSplit:
  """Tests for the document-level train/validation split.

  The property that matters is that a mixture built with HOLDOUT_EXCLUDE and
  one built with HOLDOUT_ONLY over the same config never see the same
  document, whatever order the stream arrives in.
  """

  def test_split_is_a_partition(self):
    """Every document belongs to exactly one side."""
    texts = tagged_docs(500)
    held = [t for t in texts if data_utils_mixture.is_holdout(t, 7, 0.5)]
    kept = [t for t in texts if not data_utils_mixture.is_holdout(t, 7, 0.5)]

    assert len(held) + len(kept) == len(texts)
    assert not set(held) & set(kept)

  def test_bucket_depends_only_on_text_and_seed(self):
    """The same document lands in the same bucket every time it is seen.

    This is what lets the split survive shuffling, restarts and running the
    training and validation passes in different processes.
    """
    first = data_utils_mixture.holdout_bucket("some document", 7)

    assert data_utils_mixture.holdout_bucket("some document", 7) == first
    assert data_utils_mixture.holdout_bucket("other document", 7) != first
    assert data_utils_mixture.holdout_bucket("some document", 8) != first

  def test_fraction_is_approximately_honored(self):
    """Roughly the requested share of documents is held out."""
    texts = tagged_docs(4000)
    held = sum(data_utils_mixture.is_holdout(t, 3, 0.1) for t in texts)

    assert held == pytest.approx(400, abs=60)

  def test_zero_fraction_holds_nothing_out(self):
    """A zero fraction disables the split."""
    assert not any(
      data_utils_mixture.is_holdout(t, 3, 0.0) for t in tagged_docs(200))

  def test_exclude_and_only_share_no_document(self, build, tokenizer):
    """Training and validation draw from disjoint text.

    Checks decoded markers rather than token ids: a sequence can span a
    document boundary, so the unit that must not overlap is the document.
    """
    texts = tagged_docs(400)

    def markers(holdout):
      dataset = build([("a", 1.0, texts)], holdout=holdout,
                      holdout_fraction=0.25, holdout_seed=11)
      seen = set()
      for inputs, _ in take(dataset, 12):
        seen |= markers_in(tokenizer, inputs)
      return seen

    excluded = markers(data_utils_mixture.HOLDOUT_EXCLUDE)
    only = markers(data_utils_mixture.HOLDOUT_ONLY)

    assert excluded and only
    assert not excluded & only

  def test_all_mode_reads_every_document(self, build):
    """The default mode does not filter anything."""
    dataset = build([("a", 1.0, docs(50))],
                    holdout=data_utils_mixture.HOLDOUT_ALL)
    take(dataset, 5)

    assert dataset.get_stats()["a"]["docs_skipped"] == 0

  def test_holdout_is_off_by_default(self, build):
    """A mixture built without asking for a split reads the whole corpus."""
    dataset = build([("a", 1.0, docs(50))])

    assert dataset.holdout == data_utils_mixture.HOLDOUT_ALL

  def test_skipped_documents_are_counted(self, build):
    """Stats separate documents dropped by the split from documents read."""
    dataset = build([("a", 1.0, docs(400))],
                    holdout=data_utils_mixture.HOLDOUT_ONLY,
                    holdout_fraction=0.2, holdout_seed=5)
    take(dataset, 4)
    stats = dataset.get_stats()["a"]

    assert stats["docs_skipped"] > 0
    assert stats["docs_read"] > 0

  def test_wrong_text_field_still_raises_under_holdout(self, build):
    """The split must not mask a misconfigured source.

    Skipping the other side of the split is not an empty document, so the
    empty-text guard has to keep firing on its own terms.
    """
    with time_limit():
      dataset = build([("a", 1.0, [""] * 20_000)],
                      holdout=data_utils_mixture.HOLDOUT_EXCLUDE,
                      holdout_fraction=0.5)
      with pytest.raises(RuntimeError, match="no text in field"):
        take(dataset, 1)

  def test_source_that_cannot_be_split_raises(self, tmp_path, tokenizer,
                                              fake_hub):
    """A source repeating one document raises rather than spinning forever.

    dataset='local' yields the same text on every pass, so one side of the
    split is always empty. Without the skip guard this loops at zero
    throughput with nothing in the log to say why.
    """
    monkeyed = MixtureDataset.MAX_SKIPPED_DOCS
    MixtureDataset.MAX_SKIPPED_DOCS = 50
    try:
      with time_limit():
        entry = source("verdict", dataset="local")
        config = MixtureDatasetConfig(write_config(tmp_path, [entry]))
        # The bundled file is one document, so whichever side it is not on
        # can never produce data; try both and require one of them to raise.
        raised = 0
        for holdout in (data_utils_mixture.HOLDOUT_EXCLUDE,
                        data_utils_mixture.HOLDOUT_ONLY):
          dataset = MixtureDataset(
            config=config, tokenizer=tokenizer, max_length=32, batch_size=2,
            stride=32, seed=0, holdout=holdout, holdout_fraction=0.5)
          try:
            take(dataset, 1)
          except RuntimeError as e:
            assert "consecutive" in str(e)
            raised += 1
        assert raised == 1
    finally:
      MixtureDataset.MAX_SKIPPED_DOCS = monkeyed

  @pytest.mark.parametrize("kwargs, match", [
    ({"holdout": "sometimes"}, "holdout must be one of"),
    ({"holdout_fraction": 1.0}, r"holdout_fraction must be in \[0, 1\)"),
    ({"holdout_fraction": -0.1}, r"holdout_fraction must be in \[0, 1\)"),
    ({"holdout": "only", "holdout_fraction": 0.0}, "non-zero"),
  ])
  def test_invalid_holdout_settings_raise(self, build, kwargs, match):
    """Settings that cannot produce data are refused at construction."""
    with pytest.raises(ValueError, match=match):
      build([("a", 1.0, docs(4))], **kwargs)


class TestHoldoutBatches:
  """Tests for the materialized validation set."""

  @pytest.fixture
  def config_path(self, tmp_path, fake_hub):
    """A two-source config with an uneven weight split."""
    entries = []
    for name, weight, prefix in [("a", 0.75, "aq"), ("b", 0.25, "bq")]:
      entry = source(name, weight=weight)
      fake_hub[entry["dataset"]] = make_iterable(
        tagged_docs(600, prefix=prefix), field="text")
      entries.append(entry)
    return write_config(tmp_path, entries)

  def batches(self, config_path, tokenizer, num_batches=5, batch_size=4,
              **kwargs):
    """Build a validation set over the fixture config."""
    return data_utils_mixture.get_holdout_batches(
      config_path=config_path, tokenizer=tokenizer, max_length=32,
      batch_size=batch_size, stride=32, num_batches=num_batches,
      holdout_fraction=0.25, holdout_seed=11, **kwargs)

  def test_returns_requested_number_of_full_batches(self, config_path,
                                                    tokenizer):
    """The set is finite and every batch is the full shape."""
    batches = self.batches(config_path, tokenizer)

    assert len(batches) == 5
    assert all(i.shape == (4, 32) and t.shape == (4, 32) for i, t in batches)

  def test_set_is_reproducible(self, config_path, tokenizer):
    """Two builds with the same settings give byte-identical batches.

    The validation number is only comparable across runs if the set is.
    """
    first = self.batches(config_path, tokenizer)
    second = self.batches(config_path, tokenizer)

    for (a_in, a_tgt), (b_in, b_tgt) in zip(first, second):
      assert np.array_equal(np.asarray(a_in), np.asarray(b_in))
      assert np.array_equal(np.asarray(a_tgt), np.asarray(b_tgt))

  def test_composition_matches_the_configured_weights(self, config_path,
                                                      tokenizer):
    """Sources are apportioned exactly, not sampled.

    A weighted sample of 40 sequences would drift by several points; the
    validation mixture is supposed to match the training mixture.
    """
    counts = data_utils_mixture._allocate_sequences([0.75, 0.25], 40)

    assert counts == [30, 10]

  def test_allocation_sums_to_the_total(self):
    """Rounding never loses or invents a sequence."""
    for total in range(1, 60):
      counts = data_utils_mixture._allocate_sequences([0.45, 0.3, 0.25], total)
      assert sum(counts) == total

  def test_batches_mix_sources(self, config_path, tokenizer):
    """A batch is a mixture, not a block of one source."""
    batches = self.batches(config_path, tokenizer, num_batches=6,
                           batch_size=8)
    mixed = [
      {m[:2] for m in markers_in(tokenizer, np.asarray(inputs))}
      for inputs, _ in batches
    ]

    assert any(len(prefixes) > 1 for prefixes in mixed)

  def test_validation_never_overlaps_training(self, config_path, tokenizer):
    """The whole point: no validation document is ever trained on."""
    val_markers = set()
    for inputs, _ in self.batches(config_path, tokenizer, num_batches=6):
      val_markers |= markers_in(tokenizer, np.asarray(inputs))

    train = data_utils_mixture.get_mixture_dataset(
      config_path=config_path, tokenizer=tokenizer, max_length=32,
      batch_size=4, stride=32, seed=0, shuffle_buffer_size=0,
      holdout=data_utils_mixture.HOLDOUT_EXCLUDE,
      holdout_fraction=0.25, holdout_seed=11)
    train_markers = set()
    for inputs, _ in take(train, 40):
      train_markers |= markers_in(tokenizer, inputs)

    assert val_markers and train_markers
    assert not val_markers & train_markers

  @pytest.mark.parametrize("num_batches, batch_size", [(0, 4), (5, 0)])
  def test_non_positive_sizes_raise(self, config_path, tokenizer,
                                    num_batches, batch_size):
    """An empty validation set is a configuration error, not an empty list."""
    with pytest.raises(ValueError, match="must be positive"):
      self.batches(config_path, tokenizer, num_batches=num_batches,
                   batch_size=batch_size)


class TestStatsLogging:
  """get_stats() feeds the stats file, which feeds the viewer's source table.

  The fields are a contract across three files, so it is checked against a real
  mixture rather than a hand-written dict.
  """

  # Every key the viewer reads out of a logged source record.
  VIEWER_FIELDS = {'docs_read', 'docs_skipped', 'tokens_read',
                   'sequences_generated', 'trained_tokens', 'actual_weight',
                   'target_weight', 'buffer_size', 'epoch'}

  def test_logged_stats_round_trip(self, build, tmp_path):
    dataset = build([
      ("a", 0.75, [f"alpha document {i} " * 40 for i in range(20)]),
      ("b", 0.25, [f"beta document {i} " * 40 for i in range(20)]),
    ], max_length=16, batch_size=4)
    take(dataset, 25)

    path = tmp_path / 'run' / 'stats.jsonl'
    with StatsLogger(path, total_steps=25) as logger:
      logger.log_sources(25, dataset.get_stats(),
                         batches=dataset.batches_generated)

    record = read_stats(path)['sources'][0]
    assert record['step'] == 25
    assert record['batches'] == dataset.batches_generated == 25
    assert set(record['sources']) == {"a", "b"}

    for name, stats in record['sources'].items():
      assert self.VIEWER_FIELDS <= set(stats), f"{name} lost a field in the log"
      assert stats['trained_tokens'] == stats['sequences_generated'] * 16
      assert 0.0 <= stats['actual_weight'] <= 1.0

    shares = [s['actual_weight'] for s in record['sources'].values()]
    assert sum(shares) == pytest.approx(1.0)
    assert record['sources']["a"]['target_weight'] == pytest.approx(0.75)


class TestSeedStats:
  """Tests for carrying usage counters across a resume."""

  def test_seeded_counters_continue_instead_of_restarting(self, build):
    """A resumed mixture keeps counting from the earlier run's totals."""
    first = build([("a", 0.5, docs(20)), ("b", 0.5, docs(20, "beta"))],
                  max_length=32, batch_size=8, seed=3)
    take(first, 10)
    before = first.get_stats()

    resumed = build([("a", 0.5, docs(20)), ("b", 0.5, docs(20, "beta"))],
                    max_length=32, batch_size=8, seed=3)
    resumed.seed_stats(before, batches=first.batches_generated)
    take(resumed, 10)
    after = resumed.get_stats()

    assert resumed.batches_generated == 20
    for name, stats in after.items():
      assert stats["sequences_generated"] > before[name]["sequences_generated"]
      assert stats["docs_read"] >= before[name]["docs_read"]
      assert stats["trained_tokens"] == stats["sequences_generated"] * 32
    total = sum(s["sequences_generated"] for s in after.values())
    assert total == 20 * resumed.batch_size

  def test_seeding_before_iteration_reports_the_earlier_totals(self, build):
    """Stats read straight after seeding equal what was seeded."""
    dataset = build([("a", 1.0, docs(4))], max_length=32)
    dataset.seed_stats({"a": {"docs_read": 7, "docs_skipped": 2,
                              "tokens_read": 900,
                              "sequences_generated": 5, "epoch": 3}},
                       batches=4)
    stats = dataset.get_stats()["a"]

    assert stats["docs_read"] == 7
    assert stats["docs_skipped"] == 2
    assert stats["tokens_read"] == 900
    assert stats["sequences_generated"] == 5
    assert stats["trained_tokens"] == 5 * 32
    assert stats["epoch"] == 3
    assert dataset.batches_generated == 4

  def test_sources_absent_from_the_statistics_are_left_alone(self, build):
    """Resuming after a mixture edit seeds what it can and ignores the rest."""
    dataset = build([("a", 0.5, docs(4)), ("b", 0.5, docs(4, "beta"))],
                    max_length=32)
    dataset.seed_stats({"a": {"sequences_generated": 5},
                        "gone": {"sequences_generated": 99}}, batches=2)
    stats = dataset.get_stats()

    assert stats["a"]["sequences_generated"] == 5
    assert stats["b"]["sequences_generated"] == 0
    assert set(stats) == {"a", "b"}

  def test_totals_survive_a_resume_through_the_stats_file(self, build, tmp_path):
    """The full loop: log, read the totals back, seed a fresh mixture, log again."""
    path = tmp_path / 'run' / 'stats.jsonl'
    sources = [("a", 0.5, docs(20)), ("b", 0.5, docs(20, "beta"))]

    first = build(sources, max_length=32, batch_size=8, seed=3)
    take(first, 10)
    with StatsLogger(path, total_steps=20) as logger:
      logger.log_sources(10, first.get_stats(), batches=first.batches_generated)

    carried = stats_logger.read_resume_state(path, start_step=10)
    resumed = build(sources, max_length=32, batch_size=8, seed=3)
    resumed.seed_stats(carried['sources'], batches=carried['batches'])
    take(resumed, 10)
    with StatsLogger(path, total_steps=20, start_step=10,
                     carried=carried) as logger:
      logger.log_sources(20, resumed.get_stats(),
                         batches=resumed.batches_generated)

    final = stats_logger.read_resume_state(path, start_step=20)
    assert final['batches'] == 20
    # Twenty batches of eight sequences, whichever run drew them.
    assert sum(s['sequences_generated']
               for s in final['sources'].values()) == 20 * 8
    assert sum(s['trained_tokens'] for s in final['sources'].values()) == 20 * 8 * 32
