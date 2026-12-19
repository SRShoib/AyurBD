# Run order (Phase 3)

PowerShell, from the project root, with the virtual environment active (`.venv\Scripts\activate`).
Step 0 is done (all seven sets built and checked, 2026-12-15). Step 1 is done (`runs/tune_v2`, 2026-12-16). Step 2 is done (9 runs, 2026-12-16). Step 3 is done (7 runs, 2026-12-18). Step 8 (BioCLIP and tables) is done.
**Steps 4 to 7 are deferred (2026-12-19): they can be run later with the commands below; none has run.**

Run nothing else that needs memory next to a training run (16 GB RAM): on 2026-12-15 tuning and an
augmented-set build side by side ran the machine out of memory and both stopped. Close the browser and
extra editor windows first.

If a split file is rebuilt (`make_protocol_split --overwrite`), its augmented set must be made
again (delete its `augmented_meta.json`, then run step 0).

Do not change `ml/ayurleaf/`, the split files, the manifests or the text prototypes between the
first and the last run; this includes the deferred steps, or their runs stop being comparable. Tuning refuses to resume after such a change; the other runs do not check.

Times are estimates from measured speeds (RTX 4060 Ti, 224 px: about 59 s per epoch on `raw` / `pre`,
115 s on `aug`; baselines 91 to 195 s on `aug`, from their seconds per step). Best epoch and early
stopping count only from epoch 20 on, for every model, so a healthy run trains **at least 40 epochs**.
The 60-epoch column is a run whose best epoch is 40. How long the runs really take is not measured.
Test evaluation and figures come on top.

Deferred runs (updated 2026-12-18 from the epoch times of the finished runs: about 124 s on full
`aug` for the proposed model; the sizes of the other sets are scaled from that):

| step | what | runs | 40 epochs (minimum) | 60 epochs |
|---|---|---|---|---|
| 4 | ablation, `aug`, seed 1 | 2 | 2.8 h | 4.1 h |
| 5 | LODO: proposed with and without source invariance (8), ConvNeXt-T (4) | 12 | 12.6 h | 19.0 h |
| 6 | open-set rotations, `aug`, seed 1 | 3 | 3.4 h | 5.2 h |
| 7 | few-shot: proposed with and without text prototypes, ConvNeXt-T; k = 5 and 10, seeds 1 2 3 | 18 | 5.0 h | 7.5 h |
| 4 to 7 | total | 35 | **24 h** | **36 h** |

Test evaluation and figures come on top. The few-shot epoch time (about 25 s) is the least certain.
Steps 0 to 3 and 8 are done.

Steps 2 to 7 need `ml/configs/best_config.yaml`, which step 1 writes. After step 1 they can be
run in any order. Step 8 and the result tables use new files in `ml/tools/` only, so they do not disturb the resume
check. After running a deferred step, run `make_tables` again (LODO and few-shot tables are not
written yet).

## Helper (paste once per terminal)

Skips a run whose `results.json` holds test results; an unfinished run folder is started again from epoch 1.

```powershell
function Start-Run([string]$Out, [string[]]$Flags) {
    $r = "$Out/results.json"
    if ((Test-Path $r) -and (Select-String -Path $r -Pattern '^  "test":' -Quiet)) {
        "skip $Out (finished)"; return
    }
    python -m ayurleaf.train --config ml/configs/best_config.yaml --out-dir $Out --overwrite @Flags
}
```

## 0. Augmented sets (run while nothing is training)

```powershell
foreach ($p in Get-ChildItem data/processed/protocols -Directory) {
    $d = "data/processed/protocols/$($p.Name)"
    if (Test-Path "$d/augmented_meta.json") { "skip $d"; continue }
    python -m ml.tools.augment generate --split "$d/split.csv" --out-root $d --pre-root data/processed --workers 4
}
```

## 1. Tuning

```powershell
# v1 (runs/tune, 12 of 16 trials collapsed) is kept as a record; best_config_v1.yaml is its unused copy
python -m ml.tools.tune --space ml/configs/search_space_v2.yaml --dry-run   # lists the 16 trials, trains nothing
python -m ml.tools.tune --space ml/configs/search_space_v2.yaml             # runs/tune_v2; writes ml/configs/best_config.yaml when all are done
```

## 2. Proposed model, final runs

```powershell
foreach ($v in "raw", "pre", "aug") {
    foreach ($s in 1, 2, 3) {
        Start-Run "runs/final/proto_${v}_s$s" @("--variant", $v, "--seed", "$s")
    }
}
```

## 3. Baselines

```powershell
python -m ml.tools.baselines --model all --seeds 1 --variant aug
```

## 4. Ablation (deferred)

The full model is `runs/final/proto_aug_s1` from step 2.

```powershell
Start-Run "runs/ablation/base_aug_s1" @("--variant", "aug", "--seed", "1", "--no-text-prototypes", "--no-domain")
Start-Run "runs/ablation/text_aug_s1" @("--variant", "aug", "--seed", "1", "--no-domain")
```

## 5. Leave one dataset out (deferred)

Main comparison: proposed (`_grl`) vs ConvNeXt-T. Secondary: with vs without source invariance.

```powershell
foreach ($src in "BD7Species", "BDMedicinalPlant", "MedicinalLeafBD", "Mymensingh") {
    $d = "data/processed/protocols/lodo_$src"
    $f = @("--variant", "aug", "--seed", "1", "--split", "$d/split.csv", "--aug-manifest", "$d/augmented_manifest.csv")
    Start-Run "runs/lodo/lodo_${src}_grl_s1" $f
    Start-Run "runs/lodo/lodo_${src}_nogrl_s1" ($f + "--no-domain")
    python -m ml.tools.baselines --model convnext_t --seeds 1 --variant aug --split "$d/split.csv" --aug-manifest "$d/augmented_manifest.csv" --out-root runs/lodo --tag "lodo_$src"
}
```

## 6. Open-set rotations (deferred)

```powershell
foreach ($i in 1, 2, 3) {
    $d = "data/processed/protocols/rotation_$i"
    Start-Run "runs/openset/rotation_${i}_s1" @("--variant", "aug", "--seed", "1", "--split", "$d/split.csv", "--aug-manifest", "$d/augmented_manifest.csv")
}
# max-softmax open-set rows (co-primary with max cosine for the rotations)
python -m ml.tools.openset_softmax --runs runs/openset
```

## 7. Few-shot (deferred)

The splits are built (`python -m ml.tools.make_fewshot_split`). No augmentation: the manifest only
repeats the k images to 100 rows per species, so that an epoch has 93 batches (confirmed
2026-12-19, the same for all three models).

```powershell
foreach ($k in 5, 10) {
    $d = "data/processed/protocols/fewshot_k$k"
    foreach ($s in 1, 2, 3) {
        Start-Run "runs/fewshot/fewshot_k${k}_s$s" @("--variant", "aug", "--seed", "$s", "--split", "$d/split.csv", "--aug-manifest", "$d/augmented_manifest.csv")
        Start-Run "runs/fewshot/fewshot_k${k}_notext_s$s" @("--variant", "aug", "--seed", "$s", "--split", "$d/split.csv", "--aug-manifest", "$d/augmented_manifest.csv", "--no-text-prototypes")
    }
    python -m ml.tools.baselines --model convnext_t --seeds 1 2 3 --variant aug --split "$d/split.csv" --aug-manifest "$d/augmented_manifest.csv" --out-root runs/fewshot --tag "fewshot_k$k"
}
# max-softmax open-set rows (Gustavia) of the ProtoNet runs
python -m ml.tools.openset_softmax --runs runs/ablation runs/fewshot
```

## 8. BioCLIP and result tables (done)

```powershell
python -m ml.tools.bioclip                    # zero-shot + linear probe, runs/bioclip (refuses to run twice)
python -m ml.tools.openset_softmax --runs runs/final
python -m ml.tools.infer_time                 # GPU must be free
python -m ml.tools.make_tables                # reports/tables/phase3
```

Later and optional: preprocessing ablation, Grad-CAM figures.

## Post-hoc checks, inference only (done 2026-12-19)

```bash
python -m ml.tools.shortcut_check masks --workers 4   # CPU, about 15 min
python -m ml.tools.shortcut_check run                 # GPU
python -m ml.tools.gradcam
python -m ml.tools.make_tables                        # adds the shortcut tables to tables.md
```
