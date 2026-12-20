# Phase 4: second-turn faithfulness

Run `second_turn_20261220_125647`, replaying `eval_20261220_122834`; LLM gpt-6-luna. This measure was added after that run's results were seen (2026-12-20). The right condition is picked with the gold label, so it says nothing about how often a user picks it. Queries that lead to the same prompt share one draft, counted once. Only copied names, doses and their sources are counted, not the free text of a draft. Claims within one draft are not independent, so no interval is given for them. The drafts are not shown to users.

| measure | value |
|---|---|
| queries replayed (offered the right condition) | 83 |
| answered with folk uses only (nothing to draft) | 0 |
| answered with preparations after the pick | 83 |
| ... of which show a dose | 77 |
| told to see a doctor after the pick | 0 |
| no preparation to show | 0 |
| distinct model drafts | 62 |
| model calls that failed | 0 |
| drafts with every copied name and dose supported | 61/62 = 0.984 [0.914, 0.997] |
| copied names and doses supported | 830/831 = 0.999 |
| ... names | 557/557 = 1.000 |
| ... doses with their source and page | 273/274 = 0.996 |
| drafts rejected by the post-check | 12/62 = 0.194 |
