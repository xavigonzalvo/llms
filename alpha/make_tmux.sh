#!/bin/bash
#
# Multiple panes ctrl+b o
#
# Usage: ./make_tmux.sh [2|3]      (default: 2)
#
# Layout with 2 panes:
#   +-------------------+-------------------+
#   |   stats_viewer    |     training      |
#   +-------------------+-------------------+
#
# Layout with 3 panes:
#   +-------------------+-------------------+
#   |    tensorboard    |   stats_viewer    |
#   +-------------------+-------------------+
#   |              training                 |
#   +---------------------------------------+

PANES="${1:-2}"
if [[ "$PANES" != "2" && "$PANES" != "3" ]]; then
  echo "Usage: $0 [2|3]" >&2
  exit 1
fi

DIR="/home/xavigonzalvo/workspace/llms/alpha"
LOGDIR="$DIR/checkpoints"
TB_CMD="source venv/bin/activate && tensorboard --logdir $LOGDIR/ --host 0.0.0.0 --port 6006"
STATS_CMD="source venv/bin/activate && python stats_viewer.py $LOGDIR --host 0.0.0.0 --port 6007"
TRAIN_CMD="source venv/bin/activate"

if [[ "$PANES" == "2" ]]; then
  tmux new-session -d -c "$DIR" \
    \; send-keys "$STATS_CMD" C-m \
    \; split-window -h -c "$DIR" \
    \; send-keys "$TRAIN_CMD" C-m \
    \; select-pane -t 1 \
    \; attach
else
  tmux new-session -d -c "$DIR" \
    \; send-keys "$TB_CMD" C-m \
    \; split-window -h -c "$DIR" \
    \; send-keys "$STATS_CMD" C-m \
    \; select-pane -t 0 \
    \; split-window -fv -c "$DIR" \
    \; send-keys "$TRAIN_CMD" C-m \
    \; select-pane -t 2 \
    \; attach
fi
