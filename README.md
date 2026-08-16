# llms

Learning and building custom LLMs from scratch, on a local GPU at home (RTX 4090, 24 GB).

Each version lives in its own self-contained folder, named down the NATO alphabet —
**Alpha, Bravo, Charlie, Delta, Echo, Foxtrot…** — with its own code, environment and README.

| version | what it is | status |
|---|---|---|
| [alpha/](alpha/README.md) | GPT-2 style decoder-only transformer (~124M) written from scratch in JAX/Flax: attention, training loop, dataset mixture, instruction tuning, sampling, and evaluation against real GPT-2. Pretrained on Wikipedia + FineWeb, then instruction-tuned. | current |
