# Experiment log

One row per run. Numbers are copied from `runs/<run>/results.json` only. Never type a number by hand; a missing number is `TODO`. Runs that do not improve are logged too.

All runs use the fixed split `data/processed/split.csv` (Phase 3.1); write its sha256 prefix in the `split` column. Derived protocols (LODO, held-out-species open-set, few-shot) write their protocol name there instead.

Data variants: `raw` (original images), `pre` (preprocessed, Phase 3.2), `aug` (`pre` + balanced offline augmentation of the train split, Phase 3.3).

## Hyperparameter tuning (validation only, no test numbers)

Trials never load the test split. Search space `ml/configs/search_space.yaml`: 16 random trials, `raw`, 20 epochs, seed 1, head lr = 10 x backbone lr. Selection by val macro-F1; trials within 0.005 of the best are ranked by strict-clean val macro-F1 (PLAN.md). Table generated from `runs/tune/trials.csv` and `runs/tune/t*/history.json`.

`collapsed` = validation macro-F1 below 0.5 at the last epoch (epoch 20) of the trial's history. 12 of 16 trials collapsed to chance level (training loss about 3.40 = ln 30), usually in epoch 2 or 3; trials 1 and 8 also gave NaN training loss. For those trials `best epoch` and `val macro-F1` come from the epochs before the collapse (mostly epoch 1) and do not describe a trained model. Trial 11 was chosen by the rule, but it dipped to 0.81 val macro-F1 at epoch 2. This search is superseded; see the stability diagnostic below. GPU driver: trials 0 to 4 ran on 591.86; the driver was updated to 610.88 on 2026-12-15 (15:37) and trials 5 to 15 ran on it.

| date | run dir | model | trial | lr backbone | lr head | weight decay | batch | label smoothing | lambda_domain | lambda_offset | embed dim | epochs | best epoch | val acc | val macro-F1 | strict-clean val macro-F1 | collapsed | GPU driver | selected |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 2026-12-15 | runs/tune/t00 | ProtoNet ConvNeXt-T | 0 | 0.0001 | 0.001 | 0.05 | 32 | 0.1 | 0.3 | 0.001 | 512 | 20 | 1 | 0.9892 | 0.9885 | 0.9849 | yes | 591.86 |  |
| 2026-12-15 | runs/tune/t01 | ProtoNet ConvNeXt-T | 1 | 0.000233 | 0.00233 | 0.0361 | 16 | 0.15 | 0.483 | 0.000131 | 256 | 20 | 1 | 0.9902 | 0.9919 | 0.9828 | yes | 591.86 |  |
| 2026-12-15 | runs/tune/t02 | ProtoNet ConvNeXt-T | 2 | 3.61e-05 | 0.000361 | 0.0253 | 16 | 0.1 | 0.158 | 0.00017 | 256 | 20 | 18 | 0.9993 | 0.9995 | 0.9976 | no | 591.86 |  |
| 2026-12-15 | runs/tune/t03 | ProtoNet ConvNeXt-T | 3 | 0.000236 | 0.00236 | 0.0725 | 48 | 0.05 | 0.227 | 0.000397 | 512 | 20 | 15 | 0.1356 | 0.0080 | 0.0077 | yes | 591.86 |  |
| 2026-12-15 | runs/tune/t04 | ProtoNet ConvNeXt-T | 4 | 0.000229 | 0.00229 | 0.0169 | 48 | 0.05 | 0.279 | 0.00349 | 256 | 20 | 1 | 0.4619 | 0.5281 | 0.5038 | yes | 591.86 |  |
| 2026-12-15 | runs/tune/t05 | ProtoNet ConvNeXt-T | 5 | 7.23e-05 | 0.000723 | 0.0353 | 32 | 0.05 | 0.248 | 0.000189 | 768 | 20 | 1 | 0.9955 | 0.9940 | 0.9861 | yes | 610.88 |  |
| 2026-12-15 | runs/tune/t06 | ProtoNet ConvNeXt-T | 6 | 7.75e-05 | 0.000775 | 0.0163 | 48 | 0.1 | 0.318 | 0.00116 | 512 | 20 | 1 | 0.9955 | 0.9970 | 0.9884 | yes | 610.88 |  |
| 2026-12-15 | runs/tune/t07 | ProtoNet ConvNeXt-T | 7 | 3.28e-05 | 0.000328 | 0.0599 | 32 | 0.15 | 0.291 | 0.00481 | 768 | 20 | 1 | 0.9955 | 0.9968 | 0.9938 | yes | 610.88 |  |
| 2026-12-15 | runs/tune/t08 | ProtoNet ConvNeXt-T | 8 | 0.000173 | 0.00173 | 0.0597 | 16 | 0 | 0.131 | 0.000913 | 512 | 20 | 4 | 0.9892 | 0.9881 | 0.9591 | yes | 610.88 |  |
| 2026-12-15 | runs/tune/t09 | ProtoNet ConvNeXt-T | 9 | 0.000111 | 0.00111 | 0.0966 | 32 | 0 | 0.368 | 0.00703 | 512 | 20 | 20 | 0.9930 | 0.9923 | 0.9878 | no | 610.88 |  |
| 2026-12-15 | runs/tune/t10 | ProtoNet ConvNeXt-T | 10 | 9.46e-05 | 0.000946 | 0.016 | 32 | 0.1 | 0.229 | 0.00168 | 512 | 20 | 19 | 0.9986 | 0.9979 | 0.9971 | no | 610.88 |  |
| 2026-12-15 | runs/tune/t11 | ProtoNet ConvNeXt-T | 11 | 9.93e-05 | 0.000993 | 0.015 | 32 | 0.05 | 0.156 | 0.00858 | 512 | 20 | 18 | 0.9983 | 0.9988 | 0.9987 | no | 610.88 | yes |
| 2026-12-15 | runs/tune/t12 | ProtoNet ConvNeXt-T | 12 | 7.96e-05 | 0.000796 | 0.0427 | 48 | 0.05 | 0.184 | 0.000731 | 256 | 20 | 1 | 0.9969 | 0.9983 | 0.9958 | yes | 610.88 |  |
| 2026-12-15 | runs/tune/t13 | ProtoNet ConvNeXt-T | 13 | 0.000113 | 0.00113 | 0.013 | 48 | 0.05 | 0.26 | 0.00148 | 512 | 20 | 1 | 0.9948 | 0.9964 | 0.9939 | yes | 610.88 |  |
| 2026-12-15 | runs/tune/t14 | ProtoNet ConvNeXt-T | 14 | 0.000108 | 0.00108 | 0.0145 | 48 | 0.15 | 0.223 | 0.0029 | 512 | 20 | 1 | 0.9948 | 0.9955 | 0.9941 | yes | 610.88 |  |
| 2026-12-15 | runs/tune/t15 | ProtoNet ConvNeXt-T | 15 | 0.000126 | 0.00126 | 0.0195 | 32 | 0.15 | 0.174 | 0.00313 | 768 | 20 | 1 | 0.0716 | 0.0727 | 0.0812 | yes | 610.88 |  |

### Stability diagnostic (2026-12-15, validation only)

`python -m ml.tools.diagnose_grl --epochs 5 --seed 1`, default config (the settings of trial 0), `raw`, 5 epochs, with and without source invariance; per-step logs in `runs/diagnostic/<run>/steps.csv`, per-epoch in `epochs.csv`, figure `runs/diagnostic/diagnostic.png`. These runs write no `results.json`, so no metric from them is copied here. Finding: the run with source invariance collapsed in epoch 2, like trial 0; the run without it did not. In the collapsing run the norm of the unnormalised features entering the domain head grew from tens to thousands, the domain loss spiked, and the pre-clip gradient norm rose by two to three orders of magnitude, so the global clip at 1.0 left almost no gradient for the classification loss. The logit scale stayed between about 7.9 and 10.5. Cause analysis and fix: PLAN.md Phase 3 notes. After the fix (domain head on the unit-norm embedding in fp32, GRL 0 in warm-up then linear to a cap of 0.5, collapse guard) the same check, `python -m ml.tools.diagnose_grl --epochs 5 --seeds 1 2 3 --stress-lambda 0.5 --long-epochs 20` (`runs/diagnostic_fix/`, no `results.json`, so no metric is copied here), showed no collapsed run in any of its 6 arms. Re-tuning: `runs/tune_v2` (below). The v1 search above used the training code as it was before the fix; that code state is not in git, its file hashes are in `runs/tune/inputs.json`.

### Tuning v2 (2026-12-16, after the stability fix, validation only)

These trials kept the best of any of their 20 epochs; the final runs count the best epoch from epoch 20 on (PLAN.md).

`python -m ml.tools.tune --space ml/configs/search_space_v2.yaml`: the same 16 sampled trials as v1, run with the fixed training code. Table generated from `runs/tune_v2/trials.csv`. No trial collapsed; the test split was never loaded.

**Tuning v2 did not separate the settings** (all 16 trials within 0.0007 in val macro-F1), **and trial 5 was chosen by the tie-break.** Validation is saturated: that spread is far inside the 0.005 tie margin, so the choice fell to strict-clean val macro-F1, where trials 0, 5, 6 and 9 tie at 1.0000, and then to the lower backbone lr. Trial 5 was selected by that last tie-break; the search does not show that its settings are better than the others. `GRL at best epoch` is the reversal strength in the best epoch (cap 0.5). The selected settings are in `ml/configs/best_config.yaml`.

| date | run dir | model | trial | lr backbone | lr head | weight decay | batch | label smoothing | lambda_domain | lambda_offset | embed dim | epochs | best epoch | val acc | val macro-F1 | strict-clean val macro-F1 | collapsed | GRL at best epoch | GPU driver | selected |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 2026-12-16 | runs/tune_v2/t00 | ProtoNet ConvNeXt-T | 0 | 0.0001 | 0.001 | 0.05 | 32 | 0.1 | 0.3 | 0.001 | 512 | 20 | 9 | 1.0000 | 1.0000 | 1.0000 | no | 0.194 | 610.88 |  |
| 2026-12-16 | runs/tune_v2/t01 | ProtoNet ConvNeXt-T | 1 | 0.000233 | 0.00233 | 0.0361 | 16 | 0.15 | 0.483 | 0.000131 | 256 | 20 | 17 | 0.9990 | 0.9995 | 0.9987 | no | 0.417 | 610.88 |  |
| 2026-12-16 | runs/tune_v2/t02 | ProtoNet ConvNeXt-T | 2 | 3.61e-05 | 0.000361 | 0.0253 | 16 | 0.1 | 0.158 | 0.00017 | 256 | 20 | 9 | 0.9993 | 0.9996 | 0.9989 | no | 0.194 | 610.88 |  |
| 2026-12-16 | runs/tune_v2/t03 | ProtoNet ConvNeXt-T | 3 | 0.000236 | 0.00236 | 0.0725 | 48 | 0.05 | 0.227 | 0.000397 | 512 | 20 | 17 | 0.9986 | 0.9994 | 0.9988 | no | 0.417 | 610.88 |  |
| 2026-12-16 | runs/tune_v2/t04 | ProtoNet ConvNeXt-T | 4 | 0.000229 | 0.00229 | 0.0169 | 48 | 0.05 | 0.279 | 0.00349 | 256 | 20 | 15 | 0.9997 | 0.9998 | 0.9996 | no | 0.361 | 610.88 |  |
| 2026-12-16 | runs/tune_v2/t05 | ProtoNet ConvNeXt-T | 5 | 7.23e-05 | 0.000723 | 0.0353 | 32 | 0.05 | 0.248 | 0.000189 | 768 | 20 | 19 | 1.0000 | 1.0000 | 1.0000 | no | 0.472 | 610.88 | yes |
| 2026-12-16 | runs/tune_v2/t06 | ProtoNet ConvNeXt-T | 6 | 7.75e-05 | 0.000775 | 0.0163 | 48 | 0.1 | 0.318 | 0.00116 | 512 | 20 | 4 | 1.0000 | 1.0000 | 1.0000 | no | 0.055 | 610.88 |  |
| 2026-12-16 | runs/tune_v2/t07 | ProtoNet ConvNeXt-T | 7 | 3.28e-05 | 0.000328 | 0.0599 | 32 | 0.15 | 0.291 | 0.00481 | 768 | 20 | 3 | 0.9997 | 0.9998 | 0.9993 | no | 0.028 | 610.88 |  |
| 2026-12-16 | runs/tune_v2/t08 | ProtoNet ConvNeXt-T | 8 | 0.000173 | 0.00173 | 0.0597 | 16 | 0 | 0.131 | 0.000913 | 512 | 20 | 11 | 0.9993 | 0.9996 | 0.9985 | no | 0.250 | 610.88 |  |
| 2026-12-16 | runs/tune_v2/t09 | ProtoNet ConvNeXt-T | 9 | 0.000111 | 0.00111 | 0.0966 | 32 | 0 | 0.368 | 0.00703 | 512 | 20 | 18 | 1.0000 | 1.0000 | 1.0000 | no | 0.444 | 610.88 |  |
| 2026-12-16 | runs/tune_v2/t10 | ProtoNet ConvNeXt-T | 10 | 9.46e-05 | 0.000946 | 0.016 | 32 | 0.1 | 0.229 | 0.00168 | 512 | 20 | 13 | 0.9997 | 0.9998 | 0.9993 | no | 0.305 | 610.88 |  |
| 2026-12-16 | runs/tune_v2/t11 | ProtoNet ConvNeXt-T | 11 | 9.93e-05 | 0.000993 | 0.015 | 32 | 0.05 | 0.156 | 0.00858 | 512 | 20 | 4 | 0.9997 | 0.9998 | 0.9993 | no | 0.055 | 610.88 |  |
| 2026-12-16 | runs/tune_v2/t12 | ProtoNet ConvNeXt-T | 12 | 7.96e-05 | 0.000796 | 0.0427 | 48 | 0.05 | 0.184 | 0.000731 | 256 | 20 | 13 | 0.9997 | 0.9998 | 0.9993 | no | 0.305 | 610.88 |  |
| 2026-12-16 | runs/tune_v2/t13 | ProtoNet ConvNeXt-T | 13 | 0.000113 | 0.00113 | 0.013 | 48 | 0.05 | 0.26 | 0.00148 | 512 | 20 | 5 | 0.9997 | 0.9998 | 0.9993 | no | 0.083 | 610.88 |  |
| 2026-12-16 | runs/tune_v2/t14 | ProtoNet ConvNeXt-T | 14 | 0.000108 | 0.00108 | 0.0145 | 48 | 0.15 | 0.223 | 0.0029 | 512 | 20 | 17 | 0.9997 | 0.9998 | 0.9993 | no | 0.417 | 610.88 |  |
| 2026-12-16 | runs/tune_v2/t15 | ProtoNet ConvNeXt-T | 15 | 0.000126 | 0.00126 | 0.0195 | 32 | 0.15 | 0.174 | 0.00313 | 768 | 20 | 14 | 0.9993 | 0.9994 | 0.9995 | no | 0.333 | 610.88 |  |

## Baseline learning-rate sweep (stopped 2026-12-15, validation only)

Stopped by the researcher after 3 of 21 runs; baselines use a fixed rate instead (PLAN.md). `raw`, seed 1, 20 epochs, test never loaded. Run dirs under `runs/lr_sweep/`; a 4th run (DenseNet121, 3e-5) was interrupted and has no result.

| run dir | model | lr backbone | lr head | best epoch | val acc | val macro-F1 | strict-clean val macro-F1 |
|---|---|---|---|---|---|---|---|
| convnext_t_raw_lr3e-05 | ConvNeXt-T | 3e-5 | 3e-4 | 6 | 0.9997 | 0.9998 | 0.9993 |
| convnext_t_raw_lr0.0001 | ConvNeXt-T | 1e-4 | 1e-3 | 10 | 1.0000 | 1.0000 | 1.0000 |
| convnext_t_raw_lr0.0003 | ConvNeXt-T | 3e-4 | 3e-3 | 20 | 0.9986 | 0.9992 | 0.9955 |

## Final runs and baselines (test evaluated once, best-epoch checkpoint chosen by validation)

For every model the best epoch and early stopping count only from epoch 20 on (decided 2026-12-16, before any final run); max 200 epochs, patience 20.

2026-12-18: the Swin-T baseline (`runs/baselines/swin_t_aug_s1`) was interrupted by a power cut and started again from epoch 1; the interrupted attempt left no result.

| date | run dir | model / change | variant | input size | split | seed | best epoch / max | val macro-F1 | test acc | test macro-F1 | test weighted-F1 | macro AUC | open-set AUROC | params | ms / image | notes |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 2026-12-16 | runs/final/proto_raw_s1 | ProtoNet ConvNeXt-T | raw | 224 | a15c9cf8 | 1 | 20 / 40 | 1.0000 | 0.9993 | 0.9985 | 0.9993 | 0.9980 | 0.9873 | 30993253 | TODO | 2 errors of 2911; strict-clean 0.95 acc 0.9983, macro-F1 0.9982; 0.97 acc 0.9992, macro-F1 0.9985; open-set FPR at 95 TPR 0.0796, energy AUROC 0.9866 |
| 2026-12-16 | runs/final/proto_raw_s2 | ProtoNet ConvNeXt-T | raw | 224 | a15c9cf8 | 2 | 20 / 40 | 0.9996 | 0.9990 | 0.9983 | 0.9990 | 0.9983 | 0.8643 | 30993253 | TODO | 3 errors of 2911; strict-clean 0.95 acc 0.9983, macro-F1 0.9982; 0.97 acc 0.9987, macro-F1 0.9982; open-set FPR at 95 TPR 0.4602, energy AUROC 0.8374 |
| 2026-12-16 | runs/final/proto_raw_s3 | ProtoNet ConvNeXt-T | raw | 224 | a15c9cf8 | 3 | 31 / 51 | 0.9998 | 0.9983 | 0.9978 | 0.9983 | 0.9984 | 0.9732 | 30993253 | TODO | 5 errors of 2911; strict-clean 0.95 acc 0.9965, macro-F1 0.9967; 0.97 acc 0.9979, macro-F1 0.9977; open-set FPR at 95 TPR 0.1393, energy AUROC 0.9250 |
| 2026-12-16 | runs/final/proto_pre_s1 | ProtoNet ConvNeXt-T | pre | 224 | a15c9cf8 | 1 | 28 / 48 | 0.9998 | 0.9976 | 0.9968 | 0.9976 | 0.9978 | 0.9991 | 30993253 | TODO | 7 errors of 2911; strict-clean 0.95 acc 0.9939, macro-F1 0.9938; 0.97 acc 0.9971, macro-F1 0.9954; open-set FPR at 95 TPR 0.0025, energy AUROC 0.9972 |
| 2026-12-16 | runs/final/proto_pre_s2 | ProtoNet ConvNeXt-T | pre | 224 | a15c9cf8 | 2 | 20 / 40 | 0.9998 | 0.9986 | 0.9963 | 0.9986 | 0.9978 | 0.9937 | 30993253 | TODO | 4 errors of 2911; strict-clean 0.95 acc 0.9965, macro-F1 0.9942; 0.97 acc 0.9983, macro-F1 0.9963; open-set FPR at 95 TPR 0.0299, energy AUROC 0.9925 |
| 2026-12-16 | runs/final/proto_pre_s3 | ProtoNet ConvNeXt-T | pre | 224 | a15c9cf8 | 3 | 20 / 40 | 0.9998 | 0.9983 | 0.9979 | 0.9983 | 0.9981 | 0.9794 | 30993253 | TODO | 5 errors of 2911; strict-clean 0.95 acc 0.9965, macro-F1 0.9967; 0.97 acc 0.9979, macro-F1 0.9977; open-set FPR at 95 TPR 0.0249, energy AUROC 0.9334 |
| 2026-12-16 | runs/final/proto_aug_s1 | ProtoNet ConvNeXt-T | aug | 224 | a15c9cf8 | 1 | 22 / 42 | 0.9998 | 0.9986 | 0.9979 | 0.9986 | 0.9978 | 0.9546 | 30993253 | TODO | 4 errors of 2911; strict-clean 0.95 acc 0.9965, macro-F1 0.9969; 0.97 acc 0.9983, macro-F1 0.9979; open-set FPR at 95 TPR 0.2363, energy AUROC 0.9253 |
| 2026-12-16 | runs/final/proto_aug_s2 | ProtoNet ConvNeXt-T | aug | 224 | a15c9cf8 | 2 | 20 / 40 | 0.9995 | 0.9990 | 0.9981 | 0.9990 | 0.9978 | 0.8506 | 30993253 | TODO | 3 errors of 2911; strict-clean 0.95 acc 0.9974, macro-F1 0.9979; 0.97 acc 0.9987, macro-F1 0.9976; open-set FPR at 95 TPR 0.7935, energy AUROC 0.7855 |
| 2026-12-16 | runs/final/proto_aug_s3 | ProtoNet ConvNeXt-T | aug | 224 | a15c9cf8 | 3 | 41 / 61 | 0.9995 | 0.9969 | 0.9971 | 0.9969 | 0.9978 | 0.7268 | 30993253 | TODO | 9 errors of 2911; strict-clean 0.95 acc 0.9922, macro-F1 0.9950; 0.97 acc 0.9962, macro-F1 0.9969; open-set FPR at 95 TPR 0.8085, energy AUROC 0.5679 |
| 2026-12-18 | runs/baselines/convnext_t_aug_s1 | ConvNeXt-T, linear head | aug | 224 | a15c9cf8 | 1 | 20 / 40 | 0.9992 | 0.9986 | 0.9977 | 0.9986 | 0.9984 | 0.8032 | 27843198 | TODO | 4 errors of 2911; strict-clean 0.95 acc 0.9965, macro-F1 0.9951; 0.97 acc 0.9983, macro-F1 0.9972; open-set score is max softmax, FPR at 95 TPR 0.2114, energy AUROC 0.7509 |
| 2026-12-18 | runs/baselines/densenet121_aug_s1 | DenseNet121, linear head | aug | 224 | a15c9cf8 | 1 | 26 / 46 | 0.9993 | 0.9990 | 0.9983 | 0.9990 | 0.9995 | 0.9029 | 6984606 | TODO | 3 errors of 2911; strict-clean 0.95 acc 0.9974, macro-F1 0.9975; 0.97 acc 0.9987, macro-F1 0.9982; open-set score is max softmax, FPR at 95 TPR 0.2139, energy AUROC 0.9972 |
| 2026-12-18 | runs/baselines/efficientnetv2_s_aug_s1 | EfficientNetV2-S, linear head | aug | 224 | a15c9cf8 | 1 | 21 / 41 | 0.9998 | 0.9986 | 0.9980 | 0.9986 | 0.9996 | 0.8898 | 20215918 | TODO | 4 errors of 2911; strict-clean 0.95 acc 0.9965, macro-F1 0.9917; 0.97 acc 0.9983, macro-F1 0.9978; open-set score is max softmax, FPR at 95 TPR 0.2090, energy AUROC 0.8728 |
| 2026-12-18 | runs/baselines/mobilenetv3_large_aug_s1 | MobileNetV3-Large, linear head | aug | 224 | a15c9cf8 | 1 | 21 / 41 | 1.0000 | 0.9983 | 0.9976 | 0.9983 | 0.9988 | 0.9973 | 4240462 | TODO | 5 errors of 2911; strict-clean 0.95 acc 0.9957, macro-F1 0.9868; 0.97 acc 0.9979, macro-F1 0.9972; open-set score is max softmax, FPR at 95 TPR 0.0025, energy AUROC 0.9979 |
| 2026-12-18 | runs/baselines/resnet50_aug_s1 | ResNet50, linear head | aug | 224 | a15c9cf8 | 1 | 27 / 47 | 0.9996 | 0.9973 | 0.9962 | 0.9972 | 0.9989 | 0.9654 | 23569502 | TODO | 8 errors of 2911; strict-clean 0.95 acc 0.9939, macro-F1 0.9491; 0.97 acc 0.9971, macro-F1 0.9956; open-set score is max softmax, FPR at 95 TPR 0.0871, energy AUROC 0.9906 |
| 2026-12-18 | runs/baselines/swin_t_aug_s1 | Swin-T, linear head | aug | 224 | a15c9cf8 | 1 | 20 / 40 | 0.9997 | 0.9986 | 0.9976 | 0.9986 | 0.9991 | 0.7197 | 27542424 | TODO | 4 errors of 2911; strict-clean 0.95 acc 0.9965, macro-F1 0.9592; 0.97 acc 0.9983, macro-F1 0.9968; open-set score is max softmax, FPR at 95 TPR 0.4179, energy AUROC 0.7086 |
| 2026-12-18 | runs/baselines/vit_b16_aug_s1 | ViT-B/16, linear head | aug | 224 | a15c9cf8 | 1 | 36 / 56 | 0.9988 | 0.9973 | 0.9968 | 0.9972 | 0.9997 | 0.9453 | 85821726 | TODO | 8 errors of 2911; strict-clean 0.95 acc 0.9939, macro-F1 0.9814; 0.97 acc 0.9966, macro-F1 0.9963; open-set score is max softmax, FPR at 95 TPR 0.0945, energy AUROC 0.9021 |
| 2026-12-19 | runs/bioclip/bioclip_zeroshot | BioCLIP zero-shot | aug | 224 | a15c9cf8 | 1 | none (no training) | 0.3034 | 0.4377 | 0.2847 | 0.3976 | 0.9074 | 0.6676 | 86192640 | 6.0 | 1637 errors of 2911; strict-clean 0.95 acc 0.4144, macro-F1 0.2961; 0.97 acc 0.4612, macro-F1 0.2898; open-set score is max softmax, FPR at 95 TPR 0.8806, energy AUROC 0.5909; frozen image encoder |
| 2026-12-19 | runs/bioclip/bioclip_probe_s1 | BioCLIP linear probe | aug | 224 | a15c9cf8 | 1 | 21 / 41 | 0.9986 | 0.9962 | 0.9957 | 0.9962 | 0.9992 | 0.9905 | 86208030 | 6.0 | 11 errors of 2911; strict-clean 0.95 acc 0.9904, macro-F1 0.9889; 0.97 acc 0.9954, macro-F1 0.9954; open-set score is max softmax, FPR at 95 TPR 0.0348, energy AUROC 0.9816; frozen image encoder |

2026-12-19, BioCLIP: head rate chosen on `raw` validation only (val macro-F1 0.0003: 0.9965 / 0.001: 0.9993 / 0.003: 1.0000; 0.003 and 0.001 within 0.5 points, decided by strict-clean validation). A first run was stopped before it scored any test image, to add the gradient clipping of the other runs and correct its saved config, then rerun. The zero-shot prompt (`a photo of {scientific name}`) was fixed beforehand and not changed. BioCLIP was pretrained on images captioned with taxon names: an outside reference.

**Result tables, McNemar, leak sensitivity and timing** (`python -m ml.tools.make_tables`): `reports/tables/phase3/tables.md`. The `ms / image` column of the earlier rows is in its comparison table (forward pass only, batch 1, `runs/benchmark/inference/`).

### Proposed model, mean ± sample std over 3 seeds (from the rows above)

| variant | seeds | test acc | test macro-F1 | strict-clean 0.95 acc | strict-clean 0.95 macro-F1 | strict-clean 0.97 macro-F1 | open-set AUROC (max cosine) | open-set FPR at 95 TPR | open-set AUROC (energy) |
|---|---|---|---|---|---|---|---|---|---|
| raw | 3 | 0.9989 ± 0.0005 | 0.9982 ± 0.0003 | 0.9977 ± 0.0010 | 0.9977 ± 0.0009 | 0.9981 ± 0.0004 | 0.9416 ± 0.0673 | 0.2264 ± 0.2047 | 0.9163 ± 0.0750 |
| pre | 3 | 0.9982 ± 0.0005 | 0.9970 ± 0.0008 | 0.9957 ± 0.0015 | 0.9949 ± 0.0016 | 0.9965 ± 0.0012 | 0.9907 ± 0.0102 | 0.0191 ± 0.0146 | 0.9744 ± 0.0356 |
| aug | 3 | 0.9982 ± 0.0011 | 0.9977 ± 0.0006 | 0.9954 ± 0.0028 | 0.9966 ± 0.0015 | 0.9975 ± 0.0005 | 0.8440 ± 0.1140 | 0.6128 ± 0.3261 | 0.7596 ± 0.1801 |

`best epoch / max` is the best epoch over the epochs run (maximum 200). The differences between the three variants are a few test images, so the standard split does not rank them. The open-set score fixed in advance (max cosine) varies strongly between seeds; the unknown set is one species (*Gustavia*) from one source. A max-softmax score is a second result, chosen after seeing these test results (PLAN.md, 2026-12-17); its numbers are in the next table.

### Proposed model, max-softmax open-set score (second result, chosen after seeing test results)

From `openset_softmax.json` in each run folder (`python -m ml.tools.openset_softmax`); threshold from validation at 95 % TPR.

| variant | seed 1 | seed 2 | seed 3 | AUROC, mean ± sample std | FPR at 95 TPR, mean ± sample std |
|---|---|---|---|---|---|
| raw | 0.9957 | 0.9850 | 0.9984 | 0.9930 ± 0.0071 | 0.0249 ± 0.0368 |
| pre | 0.9981 | 0.9966 | 0.9996 | 0.9981 ± 0.0015 | 0.0000 ± 0.0000 |
| aug | 0.9777 | 0.9935 | 0.9912 | 0.9875 ± 0.0085 | 0.0240 ± 0.0158 |

The baselines (rows above, 1 seed each, no std) are not ranked above or below the proposed model on the standard split: the differences are a few test images. Strict-clean macro-F1 is over the 26 classes present, several with very few images, so single errors move it strongly. On the open set, compare the baselines with the proposed model's max-softmax score only.

## Post-hoc checks, inference only (2026-12-19, after the test results were seen)

### Background shortcut check (test set, 2,911 images, no training)

`python -m ml.tools.shortcut_check masks`, then `run`; numbers from `runs/shortcut/results.json`. The preprocessing had saved no mask files, so they were made again with the same u2net weights and `preprocess.yaml`: status, coverage and crop share equal the preprocessing manifest for all 2,911 images, and all 2,911 `pre` images were rebuilt from them pixel for pixel. Every one of the 16 runs reproduces its stored predictions on its normal test images. Versions, fill (ImageNet mean), 5 px widening of the greyed leaf and the 20 % visible-background threshold were fixed before scoring.

Accuracy. The first three columns are in the crop of the `pre` images (what the `pre` and `aug` models were trained on), the last four on the whole photo (what the `raw` models were trained on). Macro-F1, per-source and visible-background-only tables: `reports/tables/phase3/tables.md`. Sample sheet: `reports/figures/phase3/shortcut_conditions.png`.

| model | seeds | cut-out | cut-out, background put back | same crop, leaf greyed | original photo | photo, background greyed | photo, leaf greyed | photo, leaf box greyed |
|---|---|---|---|---|---|---|---|---|
| AyurLeaf-ProtoNet (raw) | 3 | 0.6380 ± 0.1170 | 0.8081 ± 0.0341 | 0.1816 ± 0.0378 | 0.9989 ± 0.0005 | 0.6710 ± 0.1295 | 0.4454 ± 0.0875 | 0.0799 ± 0.0175 |
| AyurLeaf-ProtoNet (pre) | 3 | 0.9982 ± 0.0005 | 0.9951 ± 0.0034 | 0.2778 ± 0.0016 | 0.9723 ± 0.0037 | 0.9749 ± 0.0053 | 0.2843 ± 0.0200 | 0.0466 ± 0.0181 |
| AyurLeaf-ProtoNet (aug) | 3 | 0.9982 ± 0.0011 | 0.9975 ± 0.0007 | 0.2365 ± 0.0275 | 0.9731 ± 0.0099 | 0.9785 ± 0.0120 | 0.2377 ± 0.0400 | 0.0270 ± 0.0022 |
| ResNet50 | 1 | 0.9973 | 0.9653 | 0.3411 | 0.8509 | 0.9430 | 0.3157 | 0.0158 |
| DenseNet121 | 1 | 0.9990 | 0.9966 | 0.2978 | 0.9468 | 0.9715 | 0.3260 | 0.0464 |
| EfficientNetV2-S | 1 | 0.9986 | 0.7279 | 0.0849 | 0.3672 | 0.9887 | 0.0773 | 0.0275 |
| MobileNetV3-Large | 1 | 0.9983 | 0.9213 | 0.1336 | 0.7183 | 0.9718 | 0.1408 | 0.0481 |
| ConvNeXt-T | 1 | 0.9986 | 0.9986 | 0.3418 | 0.9780 | 0.9715 | 0.3466 | 0.0265 |
| ViT-B/16 | 1 | 0.9973 | 0.9821 | 0.1852 | 0.8059 | 0.9519 | 0.1649 | 0.0268 |
| Swin-T | 1 | 0.9986 | 0.9973 | 0.3830 | 0.9777 | 0.9859 | 0.3250 | 0.0278 |
| no image: chance, all species | - | 0.0333 | 0.0333 | 0.0333 | 0.0333 | 0.0333 | 0.0333 | 0.0333 |
| no image: chance within source | - | 0.1127 | 0.1127 | 0.1127 | 0.1127 | 0.1127 | 0.1127 | 0.1127 |
| no image: majority class | - | 0.1391 | 0.1391 | 0.1391 | 0.1391 | 0.1391 | 0.1391 | 0.1391 |
| no image: majority class per source | - | 0.1663 | 0.1663 | 0.1663 | 0.1663 | 0.1663 | 0.1663 | 0.1663 |

What it shows, and what it does not:
- **Background without leaf or outline** (box greyed): every model is below chance within source (0.113): cut-out models 0.016 to 0.048, `raw` models 0.080 ± 0.018. No sign that the background or the dataset alone gives away the species. One weak spot: on Mymensingh images the `raw` models reach 0.29 ± 0.25 (chance within source 0.167), very uneven across seeds; DenseNet121 and MobileNetV3, trained without backgrounds, reach about the same there, so it is not clearly a learned background cue.
- **Leaf greyed, outline kept**: well above chance for most models (proposed `aug` 0.24, ConvNeXt-T 0.35, proposed `raw` 0.45; EfficientNetV2-S 0.08 is the exception). The leaf's outline is a property of the leaf; cast shadows also remain. Box greyed removes some background as well, so the two effects are not cleanly separated.
- **`raw` models depend on seeing a background**: 0.999 on photos, 0.67 ± 0.13 with the background greyed, 0.64 ± 0.12 on the cut-outs. This is sensitivity to an unfamiliar background, not proof that species is read from it (see box greyed).
- **Cut-out models on original photos**: proposed `aug` 0.973 ± 0.010, ConvNeXt-T 0.978, Swin-T 0.978, but EfficientNetV2-S 0.37, MobileNetV3 0.72, ViT 0.81, ResNet50 0.85 (baselines 1 seed; no ranking of the proposed model against ConvNeXt-T or Swin-T).
- **Limit**: the `pre` and `aug` models never saw a background, so this check cannot show a background shortcut learned by them. It also does not test cues that survive preprocessing (mask edge quality, crop scale, enhancement). BioCLIP is not included (probe head not saved; zero-shot was not trained on this data).

### Grad-CAM (standard split, test images)

`python -m ml.tools.gradcam`; figure `reports/figures/phase3/proto_aug_s1/gradcam_grid.png`, images and predictions in `gradcam_grid.csv`. Fixed rule: every species `proto_aug_s1` gets wrong at least once (*Bergera koenigii*, *Justicia adhatoda*, *Terminalia arjuna*), 2 correct images drawn with seed 42 and the first wrong one in path order; the same 9 images for ConvNeXt-T (`aug`, seed 1). Both models miss the wrong *Bergera* and *Terminalia* images; ConvNeXt-T gets the *Justicia* one right.
- For *Justicia* and *Terminalia* the maps lie mainly on the leaf.
- **For all three *Bergera koenigii* images the proposed model's maps lie mainly on the flat fill around the leaf**, ConvNeXt-T's partly too. The fill is one colour, so this may be outline evidence carried by large receptive fields or a Grad-CAM artefact; the figure cannot tell which. Do not describe the models as looking at leaf veins or texture on the strength of this figure.
- Caption limits: images were picked from the proposed model's errors only, so the grid compares no accuracies; `p` is not comparable between the models (different heads and label smoothing); maps are scaled per image.
