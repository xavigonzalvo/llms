"""Tests for the chat tool's prompt assembly and response trimming.

These cover the two places where inference can drift away from what
instruction tuning taught: the prompt the model conditions on, and where the
response is considered to have ended.
"""

import pytest

import chat_jax
from lib.data_utils_sft import render_chat
from lib.tokenizer import get_tokenizer


@pytest.fixture(scope='module')
def tok():
  return get_tokenizer()


def user(content):
  return {'role': 'user', 'content': content}


def assistant(content):
  return {'role': 'assistant', 'content': content}


# --- Response trimming -----------------------------------------------------

def test_truncate_takes_the_earliest_stop_not_the_first_listed():
  # The old loop walked the stop list in order and cut at whichever token it
  # checked first, so a response that ended and then ran on into a user turn
  # kept the end-of-text marker and everything after it.
  text = "The answer is four.<|endoftext|>junk<|user|>more"
  assert chat_jax.truncate_at_stop(
    text, chat_jax.INSTRUCTION_STOPS) == "The answer is four."


def test_truncate_returns_whole_text_when_no_stop_present():
  assert chat_jax.truncate_at_stop(
    "  an unfinished answer  ", chat_jax.INSTRUCTION_STOPS) == (
      "an unfinished answer")


def test_truncate_on_immediate_stop_gives_empty_response():
  assert chat_jax.truncate_at_stop(
    "<|endoftext|>", chat_jax.INSTRUCTION_STOPS) == ""


def test_completion_stops_ignore_role_markers():
  # A base model was never trained on the role markers, so they are ordinary
  # text in its output rather than a signal to stop.
  text = "a document mentioning <|user|> in passing"
  assert chat_jax.truncate_at_stop(text, chat_jax.COMPLETION_STOPS) == text


# --- History fitting -------------------------------------------------------

def test_fit_history_keeps_short_history_intact(tok):
  history = [user('Hi'), assistant('Hello!'), user('Bye')]
  kept, prompt, ids = chat_jax.fit_history(history, tok, budget=100)
  assert kept == history
  assert prompt == render_chat(history)
  assert len(ids) <= 100


def test_fit_history_drops_oldest_exchanges_to_fit(tok):
  history = [user('turn one ' * 20), assistant('reply one ' * 20),
             user('turn two ' * 20), assistant('reply two ' * 20),
             user('the latest question')]
  kept, prompt, ids = chat_jax.fit_history(history, tok, budget=60)
  assert len(ids) <= 60
  # Trimmed in whole exchanges, so what is left still opens on a user turn
  # and still ends on the newest one.
  assert len(kept) % 2 == 1
  assert kept[0]['role'] == 'user'
  assert kept[-1] == history[-1]
  assert prompt == render_chat(kept)


def test_fit_history_gives_up_on_a_single_over_long_turn(tok):
  # Nothing left to drop: the caller has to reject the message rather than
  # send a prompt the window cannot hold.
  history = [user('word ' * 200)]
  kept, _, ids = chat_jax.fit_history(history, tok, budget=50)
  assert kept == history
  assert len(ids) > 50


def test_fitted_prompt_still_ends_where_training_did(tok):
  history = [user('a ' * 100), assistant('b ' * 100), user('what now?')]
  _, prompt, _ = chat_jax.fit_history(history, tok, budget=40)
  assert prompt.startswith("<|user|>\n")
  assert prompt.endswith("<|assistant|>\n")


if __name__ == "__main__":
  pytest.main([__file__, "-v"])
