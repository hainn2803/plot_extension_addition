#!/bin/sh
set -eu

# Run from the Addition repository root, after activating the Python environment.
PYTHON=${PYTHON:-python}
SEEDS=${SEEDS:-"0 1 2 3 4"}
METHODS=${METHODS:-"standard 02 20 22"}
STAGE=${STAGE:-all}                   # all | train | eval
TEST_PAIR_MODE=${TEST_PAIR_MODE:-all}  # controlled | sensitive | both | all
INVARIANCE_SIZE=${INVARIANCE_SIZE:-400}
RECIPIENT=${RECIPIENT:-1}              # 1 = enabled, 0 = disabled
C_DIM=${C_DIM:-128}
T_DIM=${T_DIM:-128}
C_EPOCHS=${C_EPOCHS:-20}
T_EPOCHS=${T_EPOCHS:-20}
LR=${LR:-0.01}
TRAIN_BATCH_SIZE=${TRAIN_BATCH_SIZE:-32}
EVAL_BATCH_SIZE=${EVAL_BATCH_SIZE:-32}
# Supply fixed layer lists (comma-separated, based on CAL only).
C_LAYERS=${C_LAYERS:-"16,17,18,19,20,21,22"}
T_LAYERS=${T_LAYERS:-"18,19,20,21,22,23"}
# SDAS trains only the selected layers for each variable.
# Optional union mode uses a single trainer invocation for compatibility.
SDAS_MODE=${SDAS_MODE:-exact}
MAX_NEW_TOKENS=${MAX_NEW_TOKENS:-4}
GENERATION_CAP=${GENERATION_CAP:-8}
DATA_DIR=${DATA_DIR:-addition_controlled_data}
CACHE_DIR=${CACHE_DIR:-addition_filtered_cache}
RESULT_ROOT=${RESULT_ROOT:-runs_addition_controlled_c128_t128_fixed}
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
export PYTHONUNBUFFERED=1

case "$STAGE" in all|train|eval) ;; *) echo "Invalid STAGE=$STAGE" >&2; exit 1;; esac
case "$TEST_PAIR_MODE" in controlled|sensitive|both|all) ;; *) echo "Invalid TEST_PAIR_MODE=$TEST_PAIR_MODE" >&2; exit 1;; esac
case "$SDAS_MODE" in exact|union) ;; *) echo "Invalid SDAS_MODE=$SDAS_MODE" >&2; exit 1;; esac
case "$RECIPIENT" in 0|1) ;; *) echo "Invalid RECIPIENT=$RECIPIENT" >&2; exit 1;; esac
for method in $METHODS; do
    case "$method" in standard|02|20|22) ;; *) echo "Invalid method=$method" >&2; exit 1;; esac
done
for seed in $SEEDS; do
    case "$seed" in ''|*[!0-9]*) echo "Invalid seed=$seed" >&2; exit 1;; esac
done

# One shared configuration grid for every seed and method.
: "${C_LAYERS:?Set C_LAYERS to a comma-separated CAL-selected list}"
: "${T_LAYERS:?Set T_LAYERS to a comma-separated CAL-selected list}"
SELECTION="$RESULT_ROOT/fixed_selection.json"
SELECTED_UNION=$("$PYTHON" - "$C_LAYERS" "$T_LAYERS" "$SELECTION" <<'PYTHON_CODE'
import json
import sys
from pathlib import Path
import tempfile

c_text, t_text, output = sys.argv[1:]
c_layers = sorted(set(int(x) for x in c_text.split(',')))
t_layers = sorted(set(int(x) for x in t_text.split(',')))
if min(c_layers + t_layers) < 0:
    raise ValueError('Layers must be nonnegative')
pairs = []
for t in t_layers:
    for c in c_layers:
        if c < t:
            pairs.append({'C_layer': c, 'T_layer': t})
if not pairs:
    raise ValueError('No valid C < T configurations')
selection = {'method': 'standard', 'selection_source': 'fixed_manual_cal',
             'layers': {'C': c_layers, 'T': t_layers}, 'pairs': pairs}
path = Path(output)
path.parent.mkdir(parents=True, exist_ok=True)
if path.exists():
    if json.loads(path.read_text()) != selection:
        raise ValueError('Fixed selection changed; use a new RESULT_ROOT')
else:
    with tempfile.NamedTemporaryFile(mode='w', dir=path.parent, delete=False) as f:
        json.dump(selection, f, indent=2)
        tmp = Path(f.name)
    tmp.replace(path)
print(','.join(str(x) for x in sorted(set(c_layers + t_layers))))
PYTHON_CODE
)
printf 'Fixed grid: C=%s T=%s | SDAS mode=%s\n' "$C_LAYERS" "$T_LAYERS" "$SDAS_MODE"

if [ "$STAGE" != eval ]; then
    if [ ! -e "$DATA_DIR/train.jsonl" ] && [ ! -e "$DATA_DIR/validation.jsonl" ] && [ ! -e "$DATA_DIR/test.jsonl" ]; then
        "$PYTHON" addition_generation.py --output-dir "$DATA_DIR" --seed 0
    fi
fi
for split in train validation test; do
    if [ ! -s "$DATA_DIR/$split.jsonl" ]; then
        echo "Missing or empty split: $DATA_DIR/$split.jsonl" >&2
        exit 1
    fi
done

run_eval() {
    eval_method=$1
    eval_dir=$2
    set --
    if [ "$RECIPIENT" = 0 ]; then
        set -- --skip-recipient
    fi
    "$PYTHON" addition_eval_all.py \
        --method "$eval_method" --result-dir "$eval_dir" \
        --data-dir "$DATA_DIR" --cache-dir "$CACHE_DIR" \
        --test-pair-mode "$TEST_PAIR_MODE" --invariance-size "$INVARIANCE_SIZE" \
        --seed "$seed" --selection "$SELECTION" \
        --eval-batch-size "$EVAL_BATCH_SIZE" --max-new-tokens "$MAX_NEW_TOKENS" \
        --generation-cap "$GENERATION_CAP" "$@"
}

run_sdas() {
    "$PYTHON" addition_train_all_layers_standard.py \
        --result-dir "$SDAS_DIR" --data-dir "$DATA_DIR" --cache-dir "$CACHE_DIR" \
        --variables "$1" --layers "$2" --seed "$seed" \
        --c-dim "$C_DIM" --t-dim "$T_DIM" --c-epochs "$C_EPOCHS" --t-epochs "$T_EPOCHS" \
        --lr "$LR" --train-batch-size "$TRAIN_BATCH_SIZE" --eval-batch-size "$EVAL_BATCH_SIZE" \
        --max-new-tokens "$MAX_NEW_TOKENS" --generation-cap "$GENERATION_CAP"
}

for seed in $SEEDS; do
    SDAS_DIR="$RESULT_ROOT/sdas_seed_${seed}"
    if [ "$STAGE" != eval ]; then
        if [ "$SDAS_MODE" = exact ]; then
            run_sdas T "$T_LAYERS"
            run_sdas C "$C_LAYERS"
        else
            run_sdas T,C "$SELECTED_UNION"
        fi
        for mode in $METHODS; do
            case "$mode" in
                standard) continue;;
                02) lambda_med=0; lambda_readout=2;;
                20) lambda_med=2; lambda_readout=0;;
                22) lambda_med=2; lambda_readout=2;;
            esac
            GDAS_DIR="$RESULT_ROOT/gdas_${mode}_seed_${seed}"
            "$PYTHON" addition_train_gradual_selected.py \
                --standard-root "$SDAS_DIR" --result-dir "$GDAS_DIR" \
                --c-layers "$C_LAYERS" --t-layers "$T_LAYERS" \
                --data-dir "$DATA_DIR" --cache-dir "$CACHE_DIR" --seed "$seed" \
                --c-dim "$C_DIM" --c-epochs "$C_EPOCHS" --lr "$LR" \
                --train-batch-size "$TRAIN_BATCH_SIZE" --eval-batch-size "$EVAL_BATCH_SIZE" \
                --max-new-tokens "$MAX_NEW_TOKENS" --generation-cap "$GENERATION_CAP" \
                --lambda-med "$lambda_med" --lambda-readout "$lambda_readout"
        done
    fi
    if [ "$STAGE" != train ]; then
        for mode in $METHODS; do
            echo "===== Seed $seed: $mode TEST ($TEST_PAIR_MODE) ====="
            if [ "$mode" = standard ]; then
                run_eval standard "$SDAS_DIR"
            else
                run_eval gradual "$RESULT_ROOT/gdas_${mode}_seed_${seed}"
            fi
        done
    fi
done
