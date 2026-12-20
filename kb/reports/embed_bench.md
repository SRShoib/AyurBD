# Embedding benchmark (development queries)

50 disease-name queries, 15 out-of-scope queries, vector search only. Numbers from `runs/rag/embed_bench/results.json`.

| model | Recall@1 | Recall@5 | MRR@5 | tau_low | tau_high |
|---|---|---|---|---|---|
| multilingual-e5-base | 0.560 | 0.740 | 0.635 | 0.8169 | 0.9105 |
| bge-m3 (chosen) | 0.660 | 0.760 | 0.700 | 0.5609 | 0.8908 |

Recall@5 by query kind:

| kind | n | multilingual-e5-base | bge-m3 |
|---|---|---|---|
| bangla | 16 | 0.625 | 0.812 |
| english | 14 | 0.786 | 0.500 |
| misspelling | 10 | 0.900 | 1.000 |
| sanskrit | 10 | 0.700 | 0.800 |
