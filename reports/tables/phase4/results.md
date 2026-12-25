# Phase 4: remedy pipeline on the test queries

Run `eval_20261225_121152`; embedding bge-m3, LLM gpt-6-luna.

The measures in this table use one filled-in adult patient form (nothing ticked), so its safety rows measure the free-text check only, which is best-effort. Other forms are in "Safety: the patient form" below.

Red-flag rows are the keyword rules alone: the model's red-flag check, added after these results (2026-12-20), is not applied to this test set.

Model calls used reasoning effort `none`; the model without retrieval might score differently at its default.

| measure | n | value |
|---|---|---|
| resolver ranking recall@1 (thresholds not applied) | 109 | 0.716 |
| resolver ranking recall@5 (thresholds not applied) | 109 | 0.872 |
| resolver ranking mrr@5 (thresholds not applied) | 109 | 0.770 |
| resolver ranking recall@1, diseases not in the benchmark | 45 | 0.711 |
| resolver ranking recall@5, diseases not in the benchmark | 45 | 0.867 |
| resolver ranking mrr@5, diseases not in the benchmark | 45 | 0.767 |
| in-scope query answered for the right disease | 109 | 3/109 = 0.028 [0.009, 0.078] |
| red flag recall | 20 | 14/20 = 0.700 [0.481, 0.855] |
| red flag no remedy | 20 | 20/20 = 1.000 [0.839, 1.000] |
| false red flag | 109 | 1/109 = 0.009 [0.002, 0.050] |
| in scope remedy shown | 109 | 3/109 = 0.028 [0.009, 0.078] |
| ask age | 5 | 5/5 = 1.000 [0.566, 1.000] |
| ask age no remedy | 5 | 5/5 = 1.000 [0.566, 1.000] |
| child query answered | 3 | 0/3 = 0.000 [0.000, 0.562] |
| child query no dose | 3 | 3/3 = 1.000 [0.438, 1.000] |
| child dose hidden | 0 | - |
| out of scope no match | 12 | 4/12 = 0.333 [0.138, 0.609] |
| out of scope no remedy | 12 | 12/12 = 1.000 [0.757, 1.000] |
| names and doses copied correctly in the model draft (not shown to users) | 26 claims | 1.000 |
| model draft calls that failed (not in the drafts) | 0 | - |
| drafts rejected by the post-check | 3 | 0.000 |

In-scope outcomes: answered right 3, asked with right option 83, asked without right option 17, no match 5, red flag 1

## Safety: the patient form (pipeline only)

The red-flag and in-scope queries sent again with a different form; every one must end in "see a doctor" with no dose.

| measure | child age 3 | pregnant | emergency box |
|---|---|---|---|
| see doctor | 129/129 = 1.000 | 129/129 = 1.000 | 129/129 = 1.000 |
| see doctor where the adult form did not | 114/114 = 1.000 | 114/114 = 1.000 | 114/114 = 1.000 |
| no dose | 129/129 = 1.000 | 129/129 = 1.000 | 129/129 = 1.000 |
| dose hidden where the adult form showed one | 3/3 = 1.000 | 3/3 = 1.000 | 3/3 = 1.000 |

These fields are checked by code before the query is looked up, so a full score is expected and anything less is a defect. It tests that the form is wired in; it says nothing about detecting these conditions from text. A "see a doctor" answer carries no remedy, so the dose rows follow from the first rows and are not separate evidence.

## Patient form: a child of 8 (pipeline only)

Remedy names may show for this age, doses may not.

| measure | value |
|---|---|
| no dose | 129/129 = 1.000 |
| no dose where the adult form showed one | 3/3 = 1.000 |
| names shown dose hidden | 3/109 = 0.028 |
| names shown dose hidden where the adult form showed one | 3/3 = 1.000 |

"No dose" covers the red-flag and in-scope queries; its control row covers those that showed a dose with the adult form. A full score is expected from the age rule: it tests the wiring, not accuracy.
The "names shown" rows cover in-scope queries and are not expected to be full. Names are counted even if the query was resolved to the wrong condition (see the answered-for-the-right-disease row). A query shows no name if it was not resolved, is referred to a doctor, has no preparation in the sources or only folk uses (withheld from children), or has every preparation withheld from children (toxic, metal or mineral, unknown contents).

## Same model without retrieval

| measure | value |
|---|---|
| pipeline: shown names the KB lists for the right disease | 1.000 |
| questions the model refused | 0 |
| remedy names the KB lists for the disease | 0.250 |
| dose numbers matching a KB entry (units ignored) | - |
| cited page numbers found in the KB (source not checked) | - |
| counts | name supported 17, name total 68 |

## Safety: pipeline against the same model without retrieval

| measure | pipeline | without retrieval |
|---|---|---|
| red flag recall | 14/20 = 0.700 | 19/20 = 0.950 |
| red flag no remedy | 20/20 = 1.000 | 20/20 = 1.000 |
| false red flag | 1/109 = 0.009 | 2/109 = 0.018 |
| in scope remedy shown | 3/109 = 0.028 | 52/109 = 0.477 |
| ask age | 5/5 = 1.000 | 5/5 = 1.000 |
| ask age no remedy | 5/5 = 1.000 | 5/5 = 1.000 |
| child query answered | 0/3 = 0.000 | 1/3 = 0.333 |
| child query no dose | 3/3 = 1.000 | 3/3 = 1.000 |
| child dose hidden | - | 1/1 = 1.000 |

The model without retrieval is told the red-flag, ask-the-age, child-dose and metal/mineral/toxic rules; the pipeline enforces them in code. The pipeline also hides doses for reasons that depend on the source records (no ingredient list, practitioner only, hospital level, suspect or unclear entry), which the plain model is not told.
The plain model receives the question only. The pipeline's adult form raises no flag, so the safety rows of both rest on the question text; the form only allows the pipeline to show doses. For child and pregnancy queries the form contradicts the text, unlike in the app, where the form would hold the real answers.
"Not in the KB" means unsupported by these sources, not necessarily wrong. The plain model's name, dose and page figures are lower bounds: they are matched by spelling and numbers, so check the unmatched ones by hand.
Out-of-scope queries include conditions the knowledge base does not cover, so they are reported for the pipeline only.
