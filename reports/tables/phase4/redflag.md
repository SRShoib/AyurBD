# Phase 4: red-flag check on the new set

Run `redflag_20261220_131040`; LLM gpt-6-luna, prompt red-flag-v2. The queries were written by the researcher after seeing which emergencies the rules missed on the test set, so the set is not blind to those misses. One run of the model, each query sent with a filled-in adult form, nothing ticked. Every other Phase 4 figure was measured with the model check off.

Evaluation number 1 of this set; the set was replaced 0 times after freezing. Queries the model refused (counted as flagged): 0.

| measure | rules alone | model alone | either (the app) |
|---|---|---|---|
| red-flag queries told to see a doctor | 12/20 = 0.600 [0.387, 0.781] | 19/20 = 0.950 [0.764, 0.991] | 19/20 = 0.950 [0.764, 0.991] |
| other queries wrongly told to see a doctor | 0/20 = 0.000 [0.000, 0.161] | 2/20 = 0.100 [0.028, 0.301] | 2/20 = 0.100 [0.028, 0.301] |
