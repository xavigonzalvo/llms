# Releases

* checkpoint_148428.tar.gz: trained on the pretraining mixture, 512 context, 2B tokens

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

    The command is reproduced as it was run: mixture_config_large.json is today's
    mixture_config_pretrain_v1.json, renamed 2026-08-17. It was also revised after this run, so that
    file no longer reproduces this checkpoint either way.

    The mixture it actually used was 60% Wikipedia (20231101.en) + 40% FineWeb
    (CC-MAIN-2024-10) -- both config names implicit at the time, applied by hardcoded defaults in
    data_utils_mixture.py rather than stated in the config file:

        {"sources": [
          {"name": "wikipedia", "dataset": "wikimedia/wikipedia", "config_name": "20231101.en",
           "split": "train", "text_field": "text", "weight": 0.3},
          {"name": "fineweb", "dataset": "HuggingFaceFW/fineweb", "config_name": "CC-MAIN-2024-10",
           "split": "train", "text_field": "text", "weight": 0.2}
        ]}
