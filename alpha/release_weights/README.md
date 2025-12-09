# Releases

* checkpoint_148428.tar.gz: trained on large mixture, 512 context, 2B tokens

    python trainer.py \
      --train-steps 390625 \
      --batch-size 10 \
      --max-length 512 \
      --learning-rate 0.0005 \
      --weight-decay 0.03 \
      --warmup-steps 4000 \
      --gradient-accumulation-steps 4 \
      --checkpoint-dir ./checkpoints_large \
      --model-name gpt-124m-short-context \
      --mixture-config mixture_config_large.json \
      --logdir ./checkpoints_large/ \
      --eval-every 3906 \
      --checkpoint-every 7812 \
      --stats-every 3906
