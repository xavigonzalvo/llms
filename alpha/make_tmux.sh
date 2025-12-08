#!/bin/bash
#
# Multiple panes ctrl+b o

DIR="/home/xavigonzalvo/workspace/llms/alpha"
CMD="source venv/bin/activate && tensorboard --logdir $DIR/checkpoints_large/ --host 0.0.0.0 --port 6006"

tmux new-session -d -c "$DIR" \
  \; send-keys "$CMD" C-m \
  \; split-window -v -c "$DIR" \
  \; select-pane -t 1 \
  \; attach
