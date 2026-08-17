#!/bin/bash
#
# Multiple panes ctrl+b o
#
# Layout:
#   +-------------------+-------------------+
#   |    tensorboard    |   stats_viewer    |
#   +-------------------+-------------------+
#   |               shell                   |
#   +---------------------------------------+

DIR="/home/xavigonzalvo/workspace/llms/alpha"
LOGDIR="$DIR/checkpoints_large"
TB_CMD="source venv/bin/activate && tensorboard --logdir $LOGDIR/ --host 0.0.0.0 --port 6006"
STATS_CMD="source venv/bin/activate && python stats_viewer.py $LOGDIR --host 0.0.0.0 --port 6007"

tmux new-session -d -c "$DIR" \
  \; send-keys "$TB_CMD" C-m \
  \; split-window -h -c "$DIR" \
  \; send-keys "$STATS_CMD" C-m \
  \; select-pane -t 0 \
  \; split-window -fv -c "$DIR" \
  \; select-pane -t 2 \
  \; attach
