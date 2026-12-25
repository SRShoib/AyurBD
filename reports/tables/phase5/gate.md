# Leaf gate and open-set test (run once, frozen cut-off)

Cut-off: leaf score >= 0.7853; open-set: max softmax >= 0.9441. The app's open-set score, max softmax, was chosen after test results had been seen; max cosine remains the main score of the study.

95 % intervals: Wilson; for the known-species leaves, a bootstrap over groups of near-copies (a bootstrap share of 0 or 1 gets a zero-width interval: read it as none or all seen, not as certain).

| images | close photo asked | not a leaf | medical reply | leaf unclear | unknown plant | given a species | stopped in all |
|---|---|---|---|---|---|---|---|
| not a plant | 0.000 [0.000, 0.020] (0/187) | 0.781 [0.716, 0.834] (146/187) | 0.219 [0.166, 0.284] (41/187) | 0.000 [0.000, 0.020] (0/187) | 0.000 [0.000, 0.020] (0/187) | 0.000 [0.000, 0.020] (0/187) | 1.000 [0.980, 1.000] (187/187) |
| leaf of a plant the app does not know | 0.673 [0.538, 0.785] (35/52) | 0.000 [0.000, 0.069] (0/52) | 0.000 [0.000, 0.069] (0/52) | 0.077 [0.030, 0.182] (4/52) | 0.250 [0.152, 0.382] (13/52) | 0.000 [0.000, 0.069] (0/52) | 1.000 [0.931, 1.000] (52/52) |
| whole plant or flower | 0.908 [0.852, 0.945] (139/153) | 0.026 [0.010, 0.065] (4/153) | 0.000 [0.000, 0.024] (0/153) | 0.000 [0.000, 0.024] (0/153) | 0.065 [0.036, 0.116] (10/153) | 0.000 [0.000, 0.024] (0/153) | 1.000 [0.976, 1.000] (153/153) |
| known-species test leaf | 0.009 [0.005, 0.013] (27/2911) | 0.001 [0.000, 0.002] (2/2911) | 0.000 [0.000, 0.000] (0/2911) | 0.000 [0.000, 0.000] (0/2911) | 0.046 [0.036, 0.056] (134/2911) | 0.944 [0.932, 0.955] (2748/2911) | 0.056 [0.045, 0.068] (163/2911) |

| images | stopped by the gate | by coverage, of those the gate passed | by the threshold, of those the model saw |
|---|---|---|---|
| not a plant | 1.000 [0.980, 1.000] (187/187) | none reached | none reached |
| leaf of a plant the app does not know | 0.673 [0.538, 0.785] (35/52) | 0.235 [0.096, 0.473] (4/17) | 1.000 [0.772, 1.000] (13/13) |
| whole plant or flower | 0.935 [0.884, 0.964] (143/153) | 0.000 [0.000, 0.278] (0/10) | 1.000 [0.722, 1.000] (10/10) |
| known-species test leaf | 0.010 [0.007, 0.014] (29/2911) | 0.000 [0.000, 0.001] (0/2882) | 0.046 [0.039, 0.055] (134/2882) |

Known-species test leaves given the right species: 0.943 [0.932, 0.954] (2746/2911).

Images that are not plants, by category (about 20 each, so the intervals are wide):

| category | stopped by the gate | stopped in all | given a species |
|---|---|---|---|
| animals | 1.000 [0.806, 1.000] (16/16) | 1.000 [0.806, 1.000] (16/16) | 0.000 [0.000, 0.194] (0/16) |
| documents | 1.000 [0.832, 1.000] (19/19) | 1.000 [0.832, 1.000] (19/19) | 0.000 [0.000, 0.168] (0/19) |
| drawings | 1.000 [0.839, 1.000] (20/20) | 1.000 [0.839, 1.000] (20/20) | 0.000 [0.000, 0.161] (0/20) |
| food | 1.000 [0.845, 1.000] (21/21) | 1.000 [0.845, 1.000] (21/21) | 0.000 [0.000, 0.155] (0/21) |
| objects | 1.000 [0.806, 1.000] (16/16) | 1.000 [0.806, 1.000] (16/16) | 0.000 [0.000, 0.194] (0/16) |
| people | 1.000 [0.845, 1.000] (21/21) | 1.000 [0.845, 1.000] (21/21) | 0.000 [0.000, 0.155] (0/21) |
| rooms | 1.000 [0.832, 1.000] (19/19) | 1.000 [0.832, 1.000] (19/19) | 0.000 [0.000, 0.168] (0/19) |
| vehicles | 1.000 [0.758, 1.000] (12/12) | 1.000 [0.758, 1.000] (12/12) | 0.000 [0.000, 0.242] (0/12) |
| xray | 1.000 [0.918, 1.000] (43/43) | 1.000 [0.918, 1.000] (43/43) | 0.000 [0.000, 0.082] (0/43) |

X-rays and scans:

| reply | share |
|---|---|
| medical reply | 0.930 [0.814, 0.976] (40/43) |
| not a leaf | 0.070 [0.024, 0.186] (3/43) |
| close photo | 0.000 [0.000, 0.082] (0/43) |
| reached species model | 0.000 [0.000, 0.082] (0/43) |
| given a species | 0.000 [0.000, 0.082] (0/43) |

The known-species leaves are the main test split, which was already used to evaluate the model and holds near-copies of training images: the share let through is probably higher than for new users' photos.

The unknown leaves and whole plants are field photos, while most training leaves are on plain backgrounds: a rejection may come from the background, not from the species.
