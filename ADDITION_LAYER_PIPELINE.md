# Addition C -> T -> Y: MCQA-style layer pipeline

This pipeline follows **SDAS full layer training -> CAL evaluation and promising
layer selection -> GDAS training ONLY on those candidates**. Chain-level
test evaluation comes after training, not before GDAS.

- **C** = carry from ones column
- **T** = tens digit after carry
- **Y** = final numeric answer (possibly multi-token)

For **PLOT/DBM**, see [PLOT and DBM baselines](#plot-and-dbm-baselines).
For **GDBM-R/O**, see [Gradual DBM](#gradual-dbm).

## Re-evaluate Restore for SDAS, GDAS-R and GDAS-O

From the repository root on Tufts, check the trained handles and submit
12 independent seed-0 jobs (one method, one dimension, one GPU and a
one-hour time limit per job).

```bash
python addition_eval_restore.py --check-all
bash submit_addition_restore.sh
```

The four dimensions are 32, 64, 128 and 256. Each job uses the saved
`fixed_selection.json` or the same 27 pairs (C layers 16–22, T layers
18–23, C < T) when the file is absent. The checkpoint roots are
`runs_addition_controlled_c{d}_t{d}_fixed/{run}/trained_handles/`.
The run names are `sdas_seed_0`, `gdas_02_seed_0` (GDAS-R) and
`gdas_22_seed_0` (GDAS-O). GDAS uses the frozen T handle from its own run.

The evaluator first looks for matching `eval_configs_all_*/test_pairs.json`
in these runs. If absent, it reads the filtered C_only and C_T test cache
and uses the original same-ones invariance sampler. All decoding uses the
same answer prefix, greedy generation and numeric scoring as the DAS eval.

- **Controlled** uses C_only pairs where clean decoding gives the base answer,
  the counterfactual answer differs from the base, and patching C gives
  that counterfactual answer. Restore succeeds if restoring clean T while
  keeping the C patch recovers the base answer.
- **Sensitive** applies the same rule and pools the successful restorations
  and eligible counts over C_only and C_T before dividing.
- **Invariance** keeps all C_invariance pairs and checks the final answer
  against the base, preserving the original stability measure.

To resume a single job or read the completed sweep on CPU, use

```bash
sbatch eval_addition_restore.slurm GDAS-O 64
python read_addition_restore.py
```

Each job writes `results_addition_restore/d{d}/seed_0/{method}/` with
settings, test pairs, per-pair JSON files, `per_config.csv` and `summary.csv`.
Eligible indices refer to the saved test family. Restored predictions are
in that index order. An empty denominator yields a blank score and the
summary records how many configurations were valid. No training, readout
fitting, replay or recipient evaluation runs. Prior eval directories are
left untouched.

The reader checks for all three methods and matching test pairs, then
writes combined `per_config.csv` and `summary.csv` under
`results_addition_restore/`. Means and sample SDs weight valid layer pairs
equally. To read one finished dimension, use
`python read_addition_restore.py --dims 64`.

## Re-evaluate Restore for Addition DBM

Use the saved DBM masks from the lambda sweep. To run all 12 seed-0 jobs
on Tufts, submit from the repository root.

```bash
bash submit_addition_dbm_restore.sh
```

Each job requests one GPU for one hour and evaluates one lambda (0.1, 1,
5 or 10) and one basis (Native, standardized full PCA or Gemma Scope SAE).
To run a single job instead, use `bash submit_addition_dbm_restore.sh 0.1 pca`.
The launcher checks that all requested runs have their 7 C and 6 T handles
and that TEST pairs are available before submitting. No training or probe
fitting runs. The evaluator uses the same 27 layer pairs, C eligibility
rule, pooled Sensitive counts and full Invariance bank as DAS Restore.

All new jobs prefer the same `results_addition_restore/d64/seed_0/SDAS/test_pairs.json`.
If absent, they look for the first complete saved DBM `eval_configs_all_*/test_pairs.json`
in lambda then basis order. To pin another bank, export
`ADDITION_RESTORE_TEST_PAIRS` before submitting. A resumed job keeps its
saved TEST pairs and reuses completed configurations by path. To recompute
after changing the bank or masks, run the evaluator with `--force` on a GPU,
for example `python addition_eval_dbm_restore.py --lambda 1 --basis sae --force`.

Each job writes predictions, eligible indices, counts and scores under
`results_addition_dbm_restore/lambda_{value}/{basis}/dbm_seed_0/`.
The PCA directory is `pca_std_rfull`. The original DBM outputs are untouched.
After the jobs finish, aggregate on CPU with

```bash
python read_addition_dbm_restore.py
```

The report writes `per_config.csv` and `summary.csv` under
`results_addition_dbm_restore/`. For a subset, use e.g.
`python read_addition_dbm_restore.py --lambdas 0.1 --basis native pca sae`.
When no C patch qualifies, the score stays blank and that pair is excluded
from the mean and sample standard deviation. See `valid_configs` for coverage.

## Addition DBM lambda sweep on the 27 SDAS configurations

Run from the repository root with the existing `addition_controlled_data`.
Use **one** of these commands depending on how many jobs you want.

```bash
# All 12 independent jobs, each requesting one GPU
bash submit_addition_dbm_lambda.sh

# Just the three bases at lambda 1
bash submit_addition_dbm_lambda.sh 1.0

# Just one job, PCA at lambda 5
sbatch dbm_lambda/pca_lambda_5.sbatch
```

Each file in `dbm_lambda/*.sbatch` runs a single combination of
`0.1, 1, 5, 10` and `native, pca, sae` with seed 0. The launcher also
accepts decimal spellings such as `5.0` and an optional second argument
for the basis. Set `MCQA_ENV` to override the Tufts conda environment.
Submitting a completed or interrupted job again reuses compatible checkpoints
and completed evaluations.

The `--sdas27` option trains seven C masks at layers 16–22 and six T masks
at layers 18–23. Each mask uses 10 epochs of controlled training with
full-answer cross-entropy plus lambda times the mean soft gate. Controlled
validation IIA selects the epoch of the hard mask (logit > 0). All 27
ordered pairs with C below T from `run_addition_selected_all.sh` are kept,
including layers with low DBM IIA or zero active features. The same job
evaluates IIA and internal faithfulness on Controlled, Sensitive and
Invariance, using different recipients for transfer.

- **Native** masks residual coordinates directly.
- **PCA** fits standardized PCA separately for each variable and layer on
  paired TRAIN states. For N pairs it retains min(2N − 1, hidden size)
  directions and swaps the projected raw residual differences.
- **SAE** uses frozen Gemma Scope 2B residual JumpReLU dictionaries (16,384
  features). The first run needs Hugging Face access to
  `google/gemma-scope-2b-pt-res` or cached weights. The intervention adds
  the decoded feature change to the base residual.

Outputs go under
`results_addition_dbm_lambda/lambda_{0.1,1,5,10}/{native,pca_std_rfull,sae}/dbm_seed_0/`.
Check `summary.csv` for the 13 checkpoints, including `dbm_lambda`,
`cal_iia`, `width` (active features) and `feature_dim` (available features).
`selected_layers_dbm.csv` lists the 27 pairs. The `eval_configs_all_<hash>/`
directory holds `config_summary.csv` (one row per pair) and
`all_config_metrics.csv` (one row per metric and dataset for each pair).

### Read the DBM sweep on CPU

From the repository root, run `python read_addition_dbm_lambda.py` to print
all four lambdas for seed 0. To restrict the selection, use e.g.
`python read_addition_dbm_lambda.py --lambdas 0.1 1.0 --basis native pca sae`.
The reader checks the 27 distinct ordered pairs, uses the pooled Sensitive
columns and reports each regime separately. Each configuration receives
equal weight for the mean, sample standard deviation and mean number of
active features. `Recipient_T` measures transfer of the induced T state to
a different recipient. The detailed CSV also includes direct C transfer.

The default full report is `results_addition_dbm_lambda/addition_dbm_seed0.zip`.
It contains `summary.csv` and `per_config.csv`, also written in the adjacent
folder of the same name. Incomplete runs are listed and skipped. A partial
report gets a separate `_partial` suffix. If a run has several evaluation
profiles, pass `--profile eval_configs_all_<hash>` to select one.

## Quick start (run in this exact order)

```bash
# 1. Train SDAS, all blocks for both variables
python3 addition_train_all_layers_standard.py \
  --result-dir results_addition_standard_all_layers_seed0 \
  --layers all --variables T,C --seed 0

# 2. Evaluate CAL IIA for every SDAS handle, print/save promising C/T layers
python3 addition_eval_all_layers_standard.py \
  --result-dir results_addition_standard_all_layers_seed0 \
  --threshold-pct 5

# 3. Evaluate all 20 SDAS-selected configurations on held-out TEST
python3 addition_eval_selected.py \
  --method standard \
  --result-dir results_addition_standard_all_layers_seed0

# 4. Train GDAS ONLY on the same candidate configurations; freeze local T copies
python3 addition_train_gradual_selected.py \
  --standard-root results_addition_standard_all_layers_seed0 \
  --result-dir results_addition_gradual_selected_seed0 \
  --lambda-med 2 --lambda-readout 2 --seed 0

# 5. Evaluate GDAS from its own self-contained checkpoints (no Standard root)
python3 addition_eval_selected.py \
  --method gradual \
  --result-dir results_addition_gradual_selected_seed0 \
  --seed 0
```

The step-2 evaluation uses the **validation/CAL split only**; it does not
touch test pairs. Steps 3 and 5 evaluate the held-out TEST split.

## 0. Prepare data

Generate `addition_controlled_data/{train,validation,test}.jsonl` using
`python3 addition_generation.py` if they do not exist yet.
`addition_constants.py` (model name and HF token) stays local, as in
the existing repo. The `addition_data_load.py` filtering cache is
automatically reused when its data/model manifest matches.

## 1. Standard DAS: train ALL layers, no test evaluation

```bash
python3 addition_train_all_layers_standard.py \
  --result-dir results_addition_standard_all_layers_seed0 \
  --variables T,C \
  --layers all \
  --seed 0
```

By default the sweep uses **all model block indices** (`0..N-1`),
trains independent T handles using `T_only` and independent C handles
using `C_only`, and trains their frozen linear readouts. It saves:

```text
results_addition_standard_all_layers_seed0/
  run_manifest.json
  summary.csv                  # variable,layer,cal_iia,readout_cal_acc,...
  trained_handles/T_L0/das_t.pt
  trained_handles/T_L0/t_readout_LogisticRegression.pt
  ...
  trained_handles/C_L0/das_c.pt
  trained_handles/C_L0/c_readout_LogisticRegression.pt
```

`cal_iia` is the validation **free-autoregressive numeric output IIA**
(saved at each handle's best epoch), not teacher-forced token accuracy.
No test pairs are used for training or layer selection.

The command is resumable: existing valid checkpoints/readouts are
skipped. Subsets are supported, e.g. `--variables T --layers 12:26`
or `--variables C --layers 0,1,2`. Reuse the same result directory
only with identical seed, model, data and training hyperparameters.
Changing those requires a new result directory.

## 2. Evaluate ALL Standard layers on CAL, then select promising candidates

```bash
python3 addition_eval_all_layers_standard.py \
  --result-dir results_addition_standard_all_layers_seed0 \
  --threshold-pct 5
```

This file **actually reloads and evaluates every saved SDAS handle**,
rather than merely ranking the training log. For each layer it runs
free-autoregressive interventions on the CAL validation bank, recomputes
numeric output IIA, checks C/T readout accuracy, and writes:

```text
results_addition_standard_all_layers_seed0/
  calibration_standard/
    C_layer_00.json
    T_layer_00.json
    ...
    summary.csv              # CAL IIA + clean readout for every layer
  selected_layers_standard.json
  selected_layers_standard.csv
```

Select each variable's layers using the MCQA rule:

```
CAL_IIA(layer) >= max_CAL_IIA(variable) - 0.05
```

Five percentage **points**, not 5% relative. Take the Cartesian
product of the selected C/T layers, retaining only configurations
where `C < T`. Both the layer lists and valid pairs are printed.

**Step 4 GDAS reads this saved selection by default.** It validates
that candidate checkpoints/readouts are still identical to those
evaluated in step 2. If you change them, rerun the CAL eval first.

## 3. Evaluate Standard DAS selected configurations before GDAS

```bash
python3 addition_eval_selected.py \
  --method standard \
  --result-dir results_addition_standard_all_layers_seed0
```

This does **not** retrain. It evaluates every selected (C,T) configuration
on held-out TEST `T_only`, `C_only` and `C_T` banks. Metrics include:

- clean C/T readout
- T direct intervention: `T_after_T`, `Y_after_T`, joint accuracy
- C intervention: `C_after_C`, `T_after_C`, `Y_after_C`, joint accuracy
- Y through frozen T mediator replay: `Y_via_T_replay`
- T restoration: `Y_restored_via_T`

### Different-recipient transfer (also included by default)

The evaluator also tests **cross-question recipients** as in MCQA:
each saved donor intervention is transferred to a distinct, model-correct
TEST prompt with a different ones digit. The target `Y` is computed on
the **recipient** arithmetic context, never copied from the donor base.

For each donor family `T_only`, `C_only`, and `C_T`:
- `Y_via_T_replay_recipient_same/different`: replace T on a different
  question with the donor's source T (`T_only`) or its C-induced T
  (`C_only`, `C_T`). Here same/different refers to recipient's
  natural T versus the patched T. Correct Y = `10 * patched_T + recipient_ones`.
- For `C_only` and `C_T` also measure
  `T_after_C_recipient_same/different`,
  `Y_after_C_recipient_same/different`, and
  `Joint_T_Y_after_C_recipient_same/different`:
  patch C into a different question and evaluate the resulting T and
  free-generated Y. Here same/different refers to recipient's
  natural C versus donor C. The expected new tens digit is
  `recipient_T - recipient_C + donor_C`.

Recipients are assigned **deterministically** from model-correct
filtered TEST prompts (separate from the original donor/base prompt),
and are identical for SDAS and GDAS when using the same dataset/seed.
The assignments cannot be selected via TEST accuracy.

Previous `metrics.json` files from an evaluation run are **upgraded**
without recomputing direct/replay/restoration: rerun the SAME
`addition_eval_selected.py` command after updating the branch. Use
`--seed 0` for deterministic recipient sampling, and `--skip-recipient`
to opt out of this extra evaluation.

Recipient results are saved in `metrics.json["recipient"]` and as flat
columns such as `C_only_Y_via_T_replay_recipient_different` in
`eval_configs_<hash>/config_summary.csv`, for **both** SDAS and GDAS.

### Evaluation profiles: multiple test datasets, same format as MCQA

Both methods write an identical structure:
```text
results_addition_<standard_or_gradual>_.../
  eval_configs_0123456789/           # example hash
    eval_settings.json
    config_summary.csv
    all_config_metrics.csv
    T_L18__C_L16/
      metrics.json
      eval_faithfulness.txt
      eval_faithfulness.csv
    T_L19__C_L16/
      ...
```

The real 10-digit hash is computed from the **test dataset fingerprint**
(raw and filtered files), seed, sampling/generation settings and metric
version. The same dataset/settings produce the **same folder name in SDAS
and GDAS**, but changing the dataset creates a new independent evaluation
profile instead of overwriting previous results. Both readout and
recipient-transfer metrics are included in the same per-configuration
reports. `--data-dir` and `--cache-dir` can evaluate a different
compatible Addition dataset without changing trained handles: each profile
reads the `test` split of that dataset. The evaluator prints a warning
when test data differs from training.

For example, to use another held-out Addition dataset:

```bash
python3 addition_eval_selected.py \
  --method standard \
  --result-dir results_addition_standard_all_layers_seed0 \
  --data-dir addition_another_dataset \
  --cache-dir addition_another_filtered_cache \
  --seed 0
```

The GDAS evaluator accepts the same `--data-dir` and `--cache-dir`
options; only `--method` and `--result-dir` change. Evaluations resume
using checkpoint/data/generation signatures within each hashed profile.

## 4. GDAS: train C conditioned on each candidate T

```bash
python3 addition_train_gradual_selected.py \
  --standard-root results_addition_standard_all_layers_seed0 \
  --result-dir results_addition_gradual_selected_seed0 \
  --lambda-med 2 \
  --lambda-readout 2 \
  --seed 0
```

By default, train GDAS **only on (C,T) candidate pairs saved by the Step-2 CAL eval**.
The exact frozen **T checkpoint and T readout are copied byte-for-byte**
from Standard into the GDAS output directory **before C training**.
GDAS C training and evaluation then load these local immutable T snapshots
(no independent/retrained T in GDAS). C uses direct Y sequence loss,
a frozen-T mediator/replay loss, and a T readout loss.

The GDAS C handle is **conditional on T**: a C at layer 5 trained
against T layer 23 is distinct from a C at layer 5 trained against
T layer 24. Checkpoints are saved accordingly:

```text
results_addition_gradual_selected_seed0/
  run_manifest.json
  training_pairs.json                # original CAL-selected (C,T) grid
  summary.csv
  trained_handles/
    T_L23/
      das_t.pt                       # frozen identical SDAS T copy
      t_readout_LogisticRegression.pt
    T_L23__C_L5/
      train_signature.json
      das_c.pt
      c_readout_LogisticRegression.pt
    T_L24__C_L5/
      train_signature.json
      das_c.pt
      c_readout_LogisticRegression.pt
```

To **exhaustively sweep GDAS** (all valid pairs, `C<T`), first train
all Standard T layers (step 1), then run:

```bash
python3 addition_train_gradual_selected.py \
  --standard-root results_addition_standard_all_layers_seed0 \
  --result-dir results_addition_gradual_all_pairs_seed0 \
  --t-layers all --c-layers all --seed 0
```

This can be expensive: for an N-block model it trains
`N(N-1)/2` distinct conditional GDAS C handles, not just `2N`
independent handles. Run subsets with e.g. `--t-layers 23,24`
and `--c-layers 0:16` to reduce compute.

## 5. Evaluate GDAS on the same selected configurations, independently

```bash
python3 addition_eval_selected.py \
  --method gradual \
  --result-dir results_addition_gradual_selected_seed0 \
  --seed 0
```

The GDAS evaluation reads **only** its own local C checkpoints, local
byte-identical frozen T snapshots and `training_pairs.json`.
It does **not** access `results_addition_standard_all_layers_seed0`.
When GDAS training is extended, `training_pairs.json` retains the previously
recorded pairs and adds any new configurations. The evaluator checks
`train_signature.json` against each frozen T snapshot's SHA-256 hash
to prevent evaluating C against the wrong T handle.

### Migrate old SDAS/GDAS runs to MCQA layout (CPU only)

**Existing runs do not need retraining or GPU reevaluation.** After updating
this branch, run the migration once **before resuming training/evaluation**:

```bash
python3 addition_migrate_mcqa_layout.py \
  --standard-root results_addition_standard_all_layers_seed0 \
  --gradual-root results_addition_gradual_selected_seed0 \
  --method both
```

This migrates old `C_handles/`, `T_handles/`, `pairs/`,
`evaluation_standard/`, `evaluation_gradual/`, and the intermediate
unhashed `eval_configs/` output into MCQA-style `trained_handles/`
and `eval_configs_<hash>/` directories. All checkpoints are copied
and SHA-256 verified before old files are removed; CAL checkpoint hashes
in selections are rebased, and GDAS T snapshots are verified against
each C training signature. Missing/new evaluations are not invented.

If you only have SDAS, pass `--method standard`. If you only have GDAS
and Standard has already been migrated, pass `--method gradual`.
The migration is idempotent and does not load the model.

An **optional**, separate GDAS-specific candidate analysis is available
via `addition_select_promising_layers.py --method gradual`, which first
retains T based on the frozen Standard T CAL IIA and then retains C
conditionally within each T layer based on GDAS direct numeric CAL IIA.
To evaluate that *different subset*, explicitly pass
`--selection results_addition_gradual_selected_seed0/selected_layers_gradual.json`.
No TEST scores enter either layer selection.

Results are under
`eval_configs_<hash>/T_L23__C_L5/metrics.json` and
`eval_configs_<hash>/config_summary.csv`, with the **same file names and
metrics** as the Standard evaluation.

## Validation and caveats

- Syntax, layer selection, same/different recipients, immutable T snapshots,
  and directory/profile migrations are tested in CI without a GPU.
- Full training/inference has not been GPU-run by this change; it
  needs the original repository's model, HF credential and data.
- The new pipeline intentionally rejects legacy/incompatible
  result directories instead of silently reusing old checkpoints.
- The underlying original evaluation code uses decoded-number IIA:
  `Y` may use several generated tokens. This is intentionally retained.
- Use `python3 addition_eval_selected.py --method standard
  --result-dir ... --list-only` to inspect the selected configurations
  before loading a model.

## PLOT and DBM baselines

Use the same model/tokenizer and local `addition_constants.py` as SDAS.
The default data and evaluation settings match the Addition pipeline.
Run from the repository root. If the raw splits are absent, first run
`python addition_generation.py --output-dir addition_controlled_data --seed 0`
once. Keep existing data for comparisons.

```bash
# End to end, both methods, all layers, seeds 0 through 4, 5 percentage points.
python -u addition_mask_pipeline.py

# Small plumbing check only. Use a separate directory for real runs.
python -u addition_mask_pipeline.py --seeds 0 --layers 16,23 --threshold-pct 100 \
  --epochs 1 --plot-train-size 32 --plot-top-k 1 --plot-strengths 1 \
  --invariance-size 16 --result-root results_masks_smoke
```

For parallel Tufts runs use this sequence. Wait for each stage to succeed
before starting the next. Tasks 0–4 run PLOT and 5–9 run DBM, one seed
per task. To retry, resubmit just the failed array indices. Time limits
in the example launcher are job limits, not runtime estimates.

```bash
sbatch --array=0-9%2 run_addition_masks.slurm train
# After training completes, select on CPU using all five seeds.
python addition_mask_pipeline.py --stage select --threshold-pct 5
# After selection, evaluate exactly the saved grid on each seed.
sbatch --array=0-9%2 run_addition_masks.slurm eval
```

The same stages work without Slurm. Use `--methods plot` or `--methods dbm`
to run just one method, and `--seeds 0 1` for a smaller seed set. Select
once over **all** intended seeds. A separate `--stage eval` loads the saved
selection even when evaluating just one of these seeds. Use
`--threshold-pct 3` at selection for a three-point window. Do not run
`--stage all` independently per seed if you want a common grid.

### Separate PLOT runs with 64 active coordinates

Keep earlier sweeps intact by using a fresh result root at every stage.
For seeds 0 and 1, submit only PLOT tasks. Use separate cache roots if
other jobs are running. Wait for both tasks before selecting layers.

```bash
basis=native  # Set to pca to use the default rank of 512.
opts=(--result-root results_plot_uot64 --feature-basis "$basis")
export MASK_CACHE_ROOT="results_plot_uot64/cache_${basis}"
sbatch --wait --array=0,1 run_addition_masks.slurm train "${opts[@]}" &&
python addition_mask_pipeline.py --stage select --methods plot --seeds 0 1 --threshold-pct 3 "${opts[@]}" &&
sbatch --array=0,1 run_addition_masks.slurm eval "${opts[@]}"
```

### Tune PLOT support size on controlled CAL

Use the plural flag to fit one balanced coupling per block width at each
shortlisted layer. For each variable separately, cross widths with top-k
and strengths and select by numeric CAL IIA. Ties keep the first candidate
in CLI order. A top-k above the number of blocks uses all blocks, with
duplicate effective k values skipped. A partial last block can reduce the
actual width. No 64-coordinate cap applies. The single-width command still
defaults to 16 x 4 for reproducibility.

Example for both bases and two seeds after the Stage A runs above:

```bash
for basis in native pca; do
  MASK_CACHE_ROOT="results_plot_sweep/cache_$basis" \
  sbatch --array=0,1 --job-name="sweep_$basis" run_addition_masks.slurm train \
    --feature-basis "$basis" --result-root results_plot_sweep \
    --reuse-coarse-root results_plot_uot64 \
    --plot-block-sizes 16 32 64 128 256 --plot-top-k 1 2 4 8 \
    --plot-strengths 0.5 1 2 4 8 16
done
```

Omit `--reuse-coarse-root` to fit Stage A from scratch. Reuse checks the
matching seed and basis subdirectory, data, model and Stage A settings.
The old handles remain untouched. Each new summary row records block_size,
top_k, strength and actual width. Handle checkpoints contain the complete
CAL history and the winning fit. Use the new result root for select and eval.

```bash
# After all train tasks finish, in the training environment
for basis in native pca; do
  opts=(--feature-basis "$basis" --result-root results_plot_sweep)
  python addition_mask_pipeline.py --stage select --methods plot --seeds 0 1 \
    --threshold-pct 3 "${opts[@]}" &&
  MASK_CACHE_ROOT="results_plot_sweep/cache_$basis" \
  sbatch --array=0,1 --job-name="eval_$basis" run_addition_masks.slurm eval "${opts[@]}"
done
```

### Optional PCA features for both methods

Use the same basis and rank flags at all stages. Native remains the default.
Example with seeds 0 and 1 and the three-point CAL window (Bash):

```bash
basis=(--feature-basis pca --pca-rank 512)
sbatch --wait --array=0,1,5,6 run_addition_masks.slurm train "${basis[@]}" &&
python addition_mask_pipeline.py --stage select --seeds 0 1 --threshold-pct 3 "${basis[@]}" &&
sbatch --array=0,1,5,6 run_addition_masks.slurm eval "${basis[@]}"
```

PCA runs go under `<result-root>/pca_r512/` (512 is the configurable
default). At each layer the centered SVD uses the pooled base and source
states in C_only and T_only TRAIN, with repetitions retained. The cache
is shared across methods and seeds. No CAL or TEST examples enter PCA.
The optional PLOT subsampling cap applies to signature estimation only.
A rank above the available centered rank raises an error.

DBM learns one gate per retained PC. PLOT uses contiguous groups of PCs
ordered by decreasing variance, so rank 512 and block width 16 give 32
candidate blocks. The PCA rank is separate from the activated support.
The patch adds U diag(gate) U^T times the donor minus base state. This
preserves the complement of the retained PCs. Each saved Q already
includes U, so TEST uses the standard evaluator without refitting PCA.

### What is fitted and selected

- Training and CAL use only model-correct `C_only` and `T_only` pairs from
  train and validation, respectively. The loader reuses matching filtered
  files, or creates a controlled-only cache. Neither fitting nor selection
  needs the test file. The same frozen C/T linear readouts as SDAS are fit
  to each handle on factual controlled examples.
- **DBM** learns one feature mask per variable and layer.
  It uses masked sequence CE on the whole numeric answer, AdamW with no
  weight decay, 20 epochs by default (10 with `--sdas27`), batch 32,
  learning rate 0.01, and a sigmoid
  temperature annealed from 1 to 0.01. The optional mean-gate penalty
  `--dbm-regularization` defaults to 0. The best epoch is chosen by
  controlled numeric CAL IIA with the hard mask (logit > 0).
- **PLOT Stage A** treats each requested layer as one full residual-stream
  site at the answer-prefix token, including for PCA runs. Compute a joint
  2 x L cost matrix using full-layer swaps on controlled TRAIN. For each
  `--plot-layer-betas` value (0.1, 0.3, 1, 3), solve one-sided UOT with
  `--plot-layer-epsilon 0.5`. Rank each row by descending mass and keep
  `--plot-layer-top-k 6` layers per variable (or all if fewer). For each
  beta, average the best full-layer CAL IIA for C and the best for T.
  Choose the highest mean, breaking ties by beta input order. Unlike
  single-winner localization, **retain the entire winning shortlist** for
  each variable. Inspect `coarse_layers.json` for costs, couplings, scores,
  and per-beta shortlists. Layer ties follow ascending layer ID.
- **PLOT Stage B** fits feature blocks only on the union of those lists.
  Each variable gets a handle and readout only on its own shortlist.
  At each such layer compare intervention effects on **both**
  controlled families to the C/T one-hot changes via squared distances
  and balanced entropic OT. A swap of the other variable has zero abstract
  effect. Only the tens digit can change, so signatures use its ten logits.
  The tokenizer must encode digits individually. The default family means
  can cancel for opposite digit changes. To subdivide by ordered digit
  transitions use `--plot-signature-mode transition_label_delta_norm`.
  Defaults are 16 coordinates per block, epsilon 1 and fixed top-k 4.
  Native (2304) and PCA (512) both select 64 coordinates per variable.
  Balanced OT renormalizes the four selected masses to sum to one, then
  scales them by a strength chosen from 0.5/1/2/4/8/16 per variable and
  layer by controlled CAL IIA. This matches DAS d=64 in support size
  while retaining soft gates. Smaller or partial blocks can reduce support
  for custom ranks. To use the old Stage B grid, pass
  `--plot-block-size 64 --plot-top-k 1 2 4 --plot-strengths 0.5 1 2 4`.
  Optional `--plot-beta` switches to one-sided UOT, preserving truncated
  mass. Full-train OT is deterministic across seeds given identical logits.
  Readouts and TEST sampling remain seeded. A positive `--plot-train-size`
  caps the training rows per family via seeded sampling without replacement.
- No DAS fitting is applied to either baseline. Each saved matrix Q satisfies
  `Q Q^T = U diag(gate) U^T, with U = I for native`, so the existing evaluator implements the same
  source-minus-base update everywhere. PLOT weights can exceed one, and
  restoring a soft handle means applying that same weighted patch with
  clean T as donor. It need not completely reset the selected coordinates.
- PLOT checks each seed against its own UOT shortlist, then intersects
  shortlists per variable across seeds. A layer present on only some seeds
  cannot contribute to the mean. An empty intersection raises an error.
  DBM keeps its original exhaustive sweep.
- Each method independently averages free-generation CAL numeric IIA across
  the requested seeds per variable and layer, then uses `select_standard`
  to keep layers within the threshold of their respective maximum. The
  grid contains all and only surviving C < T pairs. An incomplete sweep
  or empty grid is an error. No test score or readout accuracy is used for
  this decision.
- TEST uses `addition_eval_all.py` with mode `all`. Controlled, pooled
  sensitive and same-ones invariance retain their original definitions.
  The evaluator reports numeric IIA, clean and intervened readouts, joint
  accuracy, replay, restoration and external transfer where defined.
  For both new methods **only different-value recipients** are sampled
  for T replay and C direct transfer. Existing DAS schedules are unchanged.

PLOT writes to `plot_uot_seed_{seed}/` under the active result root,
separate from earlier `plot_seed_{seed}/` sweeps. DBM still uses
`dbm_seed_{seed}/`. In each directory see `summary.csv`
for per-layer CAL IIA, `cal_mean.csv` and `selected_layers_{method}.json`
for selection, and `eval_configs_all_*/{config_summary,all_config_metrics}.csv`
or `eval_configs_all_*/T_L*__C_L*/metrics.json` for TEST. Reruns reuse
completed handles and compatible metrics. Use a new `--result-root` when
changing fitting settings. The checkpoint filenames retain the original
DAS layout for compatibility. Their method fields distinguish plot and dbm.

Algorithm references at the upstream revision used here:
[PLOT native](https://github.com/jchang153/causal-abstractions-ot/blob/a4d38e47eb1a06a0d8dbdf80d472ef91216c6499/experiments/mcqa/mcqa_plot_native_support.py),
[transport](https://github.com/jchang153/causal-abstractions-ot/blob/a4d38e47eb1a06a0d8dbdf80d472ef91216c6499/experiments/mcqa/mcqa_experiment/ot.py),
[DBM](https://github.com/jchang153/causal-abstractions-ot/blob/a4d38e47eb1a06a0d8dbdf80d472ef91216c6499/experiments/mcqa/mcqa_experiment/dbm.py).
These are Addition adaptations. They do not require a separate OT package,
SAE weights, or the upstream repository.

## Gradual DBM

Run from the Addition repository root after training the DBM sweep. The
default input is `results_addition_masks/dbm_seed_0/`. Each Slurm job fits
one variant for one seed and coefficient, then runs TEST on all three
regimes. The launcher checks every requested job before submitting any.
Choose one of the following commands.

```bash
# Seed 0, native, coefficient 1. Two independent jobs, one GPU each.
bash submit_gdbm.sh

# Seed 0, native, both coefficients. Four jobs on the saved DBM grid.
bash submit_gdbm.sh 0 both native

# Run seed 0 first using the mean of two completed DBM calibration sweeps.
bash submit_gdbm.sh 0 both native --selection-seeds 0 1
# Run seed 1 on the same grid.
bash submit_gdbm.sh 1 both native --selection-seeds 0 1

# Alternatively submit all eight native jobs together on that common grid.
bash submit_gdbm.sh both both native
```

For one seed, the default grid comes from its native
`selected_layers_dbm.json`. If the file is missing, the program reads the
completed DBM sweep for that seed. With `--selection-seeds 0 1` or the
two-seed launcher, it averages DBM calibration IIA over the specified
seeds. The default window is five percentage points below each variable's
best mean. Passing `--threshold-pct` also requests a fresh calculation.
The grid includes only pairs with C below T. To use an exact saved grid
for any seed, pass `--selection PATH_TO_SELECTED_LAYERS_DBM_JSON`.
No DBM selections or baseline files are modified. GDBM freezes the grid
for each run. Use a new `--result-root` to change training settings or pairs.

| Basis | C trained from scratch | Frozen T and probe |
|---|---|---|
| `native` | Native coordinates | Native DBM |
| `hybrid` | PCA | Native DBM |
| `pca` | PCA | DBM PCA of the same rank |

All three modes default to the native grid. C uses the Addition PCA fit on
pooled controlled TRAIN activations only. The rank defaults to 512.
Hybrid needs only the native DBM sweep. Full PCA also needs the T artifacts
in `results_addition_masks/pca_r512/dbm_seed_0/` for seed 0.
Override the parent directory with `--baseline-root`.

```bash
bash submit_gdbm.sh 0 1 hybrid --pca-rank 512
bash submit_gdbm.sh 0 1 pca --pca-rank 512
```

### Objective and checkpoint selection

For each pair, GDBM reuses the same seed's T mask and factual probe.
Only C mask logits are optimized. The C intervention uses the answer
prefix position. The readout target is the counterfactual tens digit in
the base context. Replay inserts the induced T projection into a fresh
base pass. Both output losses use masked sequence cross-entropy over the
complete counterfactual answer. The direct loss always has weight 1.

| Variant | Auxiliary terms with weight λ each | CAL score |
|---|---|---|
| GDBM-R | T readout | Minimum of direct IIA and T readout |
| GDBM-O | T readout and replay through T | Minimum of direct IIA, T readout and replay IIA |

The launcher sets λ to 1 or 2 and trains for 20 epochs. AdamW uses
learning rate 0.01, batch size 32 and zero weight decay. The mask penalty
defaults to zero. The sigmoid temperature decreases linearly from 1 to
0.01. Controlled C_only validation uses the hard mask (logits above zero)
and numeric free generation. The earliest highest-scoring epoch wins.
Both variants report replay, including when it is excluded from selection.
The C factual probe is fit after the mask is frozen.

### Run one variant locally or resume

```bash
python3 addition_gdbm.py --variant gdbm_o --coef 1 --seed 0 --check
python3 -u addition_gdbm.py --variant gdbm_o --coef 1 --seed 0
```

The default stage is `all`. Use `--stage train` for controlled TRAIN and
CAL only, or `--stage eval` to use the run's local T snapshots and trained
C handles. Rerunning a job reuses completed pairs and matching test
metrics. The `--force` flag refreshes test metrics only.

Results are in
`results_addition_gdbm/<native|hybrid_r512|pca_r512>/coef<1|2>/<gdbm_r|gdbm_o>_seed_<seed>/`.
Each run contains its grid, run manifest, `summary.csv` for CAL, and
`trained_handles/T_L{t}__C_L{c}/das_c.pt` with per-epoch loss components,
temperature, active width and calibration metrics. TEST files are in
`eval_configs_all_*/`, including `config_summary.csv`, `all_config_metrics.csv`
and per-pair `metrics.json`. The evaluator uses the DBM definitions of
controlled, pooled sensitive and same-ones invariance. It reports output
IIA, readouts, joint accuracy, replay, restoration and transfer to
different-value recipients where applicable. Compare runs using matching
seeds, layer pairs and TEST profile hashes.
