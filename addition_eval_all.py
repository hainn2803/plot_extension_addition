#!/usr/bin/env python3
"""Controlled/sensitive/invariance TEST evaluator for the Addition C -> T -> Y pipeline.

Drop this file into the repository root. No training/CAL changes are needed.
Sensitive means C_only + C_T for do(C), and T_only + C_T for do(T),
within the existing curated, model-correct held-out dataset.
Invariance recipient metrics are an additive extension of the v3 profile;
completed evaluations are backfilled without retraining or recomputing direct metrics.
"""
import argparse
import hashlib
import json
import random
from pathlib import Path

import torch

from addition_data_load import (
    build_pair_bank, build_factual_t_bank, get_answer_prefix_ids, load_addition_rows, read_jsonl, run_model_correctness,
)
from addition_das import collect_layer_states
from addition_neural_network import load_gemma_model
from addition_eval_selected import get_paths, load_pair
from addition_eval_profile import profile_settings
from addition_gradual_snapshot import TRAINING_SELECTION_NAME
from addition_pipeline_utils import (
    GDBM_METHODS, MASK_METHODS, dataset_signature, evaluation_signature, read_json, write_json, write_csv,
)
from addition_recipient_schedule import recipient_pool, make_schedule
from addition_eval_recipient_transfer import make_bank, transfer_y
from addition_train_standard_grid import (
    build_factual_c_bank, clean_readout, eval_c_full, eval_t_full,
    capture_t_after_c, readout_logits, run_free_generation, score_sequences,
)

VERSION = 'addition_all_v3_same_ones'
INVARIANCE_RECIPIENT_VERSION = 1  # additive; keep existing profile/signature
PAIR_TYPES = ('T_only', 'C_only', 'C_T')
VARIABLES = ('C', 'T')
MASK_EVAL_METHODS = (*MASK_METHODS, *GDBM_METHODS)
SOURCE_FIELDS = ('C_only_counterfactual', 'T_only_counterfactual', 'C_T_counterfactual')


def hash_file(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def factual_pool(raw_rows):
    """Deduplicate natural base/source prompts BEFORE clean filtering."""
    unique = {}
    for row in raw_rows:
        examples = [row["base"]]
        for field in SOURCE_FIELDS:
            examples.append(row[field]["source"])
        for example in examples:
            sample = {"prompt": example["prompt"]}
            for name in ("C", "T", "Y"):
                sample[name] = int(example[name])
            if sample["C"] not in (0, 1) or sample["T"] != sample["Y"] // 10 or not 10 <= sample["Y"] <= 99:
                raise ValueError(f"Expected 2-digit addition: {sample}")
            old = unique.get(sample["prompt"])
            if old is not None and old != sample:
                raise ValueError(f"Conflicting labels: {sample['prompt']}")
            unique[sample["prompt"]] = sample
    return [unique[prompt] for prompt in sorted(unique)]


def make_invariance_pairs(pool, variable, n_pairs, seed):
    """Same target variable and ones digit; uniformly sample distinct eligible prompts."""
    if n_pairs < 1 or variable not in VARIABLES:
        raise ValueError("Invalid pair request")
    groups = {}
    for sample in pool:
        key = (sample[variable], sample["Y"] % 10)
        groups.setdefault(key, []).append(sample)

    candidates = {}
    for base in pool:
        key = (base[variable], base["Y"] % 10)
        sources = [source for source in groups[key] if source["prompt"] != base["prompt"]]
        if sources:
            candidates[base["prompt"]] = sources
    eligible = [base for base in pool if base["prompt"] in candidates]
    capacity = sum(len(sources) for sources in candidates.values())
    if capacity < n_pairs:
        raise ValueError(f"{variable}: only {capacity} distinct ordered pairs, requested {n_pairs}")
    rng = random.Random(seed)
    pairs = []
    seen = set()
    # Draw base uniformly among eligible prompts, then source uniformly in group.
    # Rejection avoids identical prompts and duplicate ordered pairs.
    for _ in range(max(10000, n_pairs * 1000)):
        base = rng.choice(eligible)
        source = rng.choice(candidates[base["prompt"]])
        key = (base["prompt"], source["prompt"])
        if key[0] == key[1] or key in seen:
            continue
        seen.add(key)
        row = {"pair_type": f"{variable}_invariance", "base_input": key[0], "source_input": key[1]}
        for name in ("C", "T", "Y"):
            row[f"base_{name}"] = base[name]
            row[f"source_{name}"] = source[name]
        # The same-value intervention preserves the base arithmetic context.
        for name in ("C", "T", "Y"):
            row[f"{name}_after_{variable}_intervene"] = base[name]
        pairs.append(row)
        if len(pairs) == n_pairs:
            return pairs
    raise RuntimeError(f"{variable}: sampling exhausted after {len(pairs)} pairs")


def invariance_rows(args, model, tokenizer, prefix):
    # Shared cache: same settings and seed => identical banks across methods.
    test_path = Path(args.data_dir) / 'test.jsonl'
    settings = {
        'version': 1, 'pair_policy': 'same_target_variable_and_ones',
        'test_sha256': hash_file(test_path),
        'model': str(model.config._name_or_path),
        'model_commit': getattr(model.config, '_commit_hash', None),
        'tokenizer': str(tokenizer.name_or_path), 'prefix_ids': list(prefix),
        'seed': args.seed, 'eval_size': args.invariance_size,
        'max_new_tokens': args.max_new_tokens, 'generation_cap': args.generation_cap,
        'batch_size': args.eval_batch_size,
    }
    folder = Path(args.invariance_cache) / f"seed{args.seed}_n{args.invariance_size}_{digest(settings)[:10]}"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / 'pairs.json'
    if path.exists():
        saved = read_json(path)
        if saved['settings'] != settings:
            raise ValueError(f'Invariance cache mismatch: {path}')
        pairs = saved['pairs']
    else:
        pool = factual_pool(read_jsonl(test_path))
        gold = {sample['prompt']: sample['Y'] for sample in pool}
        predictions = run_model_correctness(model, tokenizer, gold,
                                            args.eval_batch_size, args.max_new_tokens)
        clean = [sample for sample in pool if predictions[sample['prompt']]['correct']]
        pairs = {}
        for variable in VARIABLES:
            pairs[variable] = make_invariance_pairs(clean, variable, args.invariance_size, args.seed)
        write_json(path, {'settings': settings, 'pairs': pairs})
    for variable in VARIABLES:
        seen = set()
        if len(pairs[variable]) != args.invariance_size:
            raise ValueError(f'Unexpected {variable} invariance size')
        for row in pairs[variable]:
            key = (row['base_input'], row['source_input'])
            if (key[0] == key[1] or key in seen
                    or row[f'base_{variable}'] != row[f'source_{variable}']
                    or row['base_Y'] % 10 != row['source_Y'] % 10):
                raise ValueError(f'Invalid {variable} invariance pair: {row}')
            seen.add(key)
            for name in ('C', 'T', 'Y'):
                if row[f'{name}_after_{variable}_intervene'] != row[f'base_{name}']:
                    raise ValueError(f'Invalid invariance target: {row}')
    print(f'[invariance pairs] {path} | sha256={digest(pairs)}', flush=True)
    return pairs


@torch.no_grad()
def clean_t_on_c(model, bank, Q_c, c, Q_t, t, W_t, b_t, bs, rows):
    base = collect_layer_states(model, bank['base_input_ids'], bank['base_attention_mask'],
                                bank['base_positions'], t, bs)
    source = collect_layer_states(model, bank['source_input_ids'], bank['source_attention_mask'],
                                  bank['source_positions'], t, bs)
    donor = collect_layer_states(model, bank['source_input_ids'], bank['source_attention_mask'],
                                 bank['source_positions'], c, bs)
    after = capture_t_after_c(model, bank, donor, Q_c, c, t, bs)
    target = torch.tensor([row['base_T'] for row in rows])
    source_target = torch.tensor([row['source_T'] for row in rows])
    before_ok = readout_logits(base, Q_t, W_t, b_t).argmax(-1).detach().cpu() == target
    source_ok = readout_logits(source, Q_t, W_t, b_t).argmax(-1).detach().cpu() == source_target
    after_ok = readout_logits(after, Q_t, W_t, b_t).argmax(-1).detach().cpu() == target
    result = {'T_base': float(before_ok.float().mean()),
              'T_source': float(source_ok.float().mean()),
              'T_correct_to_wrong_count': int((before_ok & ~after_ok).sum()),
              'T_wrong_to_correct_count': int((~before_ok & after_ok).sum())}
    if before_ok.any():
        result['T_after_C_given_clean_T_base_correct'] = float(after_ok[before_ok].float().mean())
    return result, float(after_ok.float().mean())


def with_targets(row, family):
    # Store both counterfactuals on the original pair, never relabel its type.
    pair = dict(row)
    c_diff = pair['base_C'] != pair['source_C']
    t_diff = pair['base_T'] != pair['source_T']
    expected = {'C_only': (True, False), 'T_only': (False, True),
                'C_T': (True, True)}[family]
    if (c_diff, t_diff) != expected:
        raise ValueError(f'Unexpected variable differences in {family}')
    if pair['pair_type'] != family:
        raise ValueError(f'Unexpected pair_type in {family}')

    base_y = (100 * pair['base_hundreds_out']
              + 10 * pair['base_T'] + pair['base_ones_out'])
    if c_diff:
        # Preserve the dataset's structural counterfactual for do(C).
        c_t = pair['T_after_C_intervene']
        c_y = pair['Y_after_C_intervene']
    else:
        c_t = pair['base_T']
        c_y = base_y
    t_y = (100 * pair['base_hundreds_out']
           + 10 * pair['source_T'] + pair['base_ones_out'])

    pair['target_C'] = int(c_y)
    pair['target_T'] = int(t_y)
    # Legacy field names consumed by build_pair_bank and IF metrics.
    pair['C_after_C_intervene'] = pair['source_C']
    pair['T_after_C_intervene'] = c_t
    pair['Y_after_C_intervene'] = pair['target_C']
    pair['C_after_T_intervene'] = pair['base_C']
    pair['T_after_T_intervene'] = pair['source_T']
    pair['Y_after_T_intervene'] = pair['target_T']
    return pair


def evaluation_plan(mode):
    plan = {'C': ['C_only'], 'T': ['T_only']}
    if mode != 'controlled':
        plan['C'].append('C_T')
        plan['T'].append('C_T')
    if mode == 'all':
        plan['C'].append('C_invariance')
        plan['T'].append('T_invariance')
    return plan


def prepare_banks(tokenizer, test_rows, mode, inv_pairs=None):
    prefix = get_answer_prefix_ids(tokenizer)
    families = {}
    for family in PAIR_TYPES:
        if mode == 'controlled' and family == 'C_T':
            continue
        families[family] = [with_targets(row, family) for row in test_rows[family]]
        if not families[family]:
            raise ValueError(f'Empty TEST bank: {family}')

    if mode == 'all':
        for variable in VARIABLES:
            families[f'{variable}_invariance'] = inv_pairs[variable]

    # One raw pair bank, with separate tensor views for different interventions.
    banks = {'C': {}, 'T': {}}
    factual = {'C': {}, 'T': {}}
    for variable, names in evaluation_plan(mode).items():
        for family in names:
            pairs = families[family]
            banks[variable][family] = build_pair_bank(tokenizer, pairs, variable, prefix)
            if variable == 'T':
                f = build_factual_t_bank(tokenizer, pairs, prefix)
                factual[variable][family] = dict(f, target=f['target_t'])
            else:
                factual[variable][family] = build_factual_c_bank(tokenizer, pairs, prefix)
    return families, banks, factual, prefix


def weighted(left, right, n_left, n_right):
    if set(left) != set(right) or n_left <= 0 or n_right <= 0:
        raise ValueError('Incompatible metric groups or empty sensitive stratum')
    return {key: (left[key] * n_left + right[key] * n_right) / (n_left + n_right)
            for key in left}


def add_sensitive(groups, counts):
    for variable in ('C', 'T'):
        if not groups[variable]:
            continue
        first = f'{variable}_only'
        groups[variable][f'{variable}_sensitive'] = weighted(
            groups[variable][first], groups[variable]['C_T'],
            counts[first], counts['C_T'])


def recipient_conditions(method):
    # DBM and GDBM use the same different-value recipients for each seed.
    return ('different',) if method in MASK_EVAL_METHODS else ('same', 'different')


def schedules_for(families, test_rows, seed, mode, method=None):
    # Keep the same factual TEST recipient pool and the old per-intervention seeds.
    pool = recipient_pool(test_rows)
    offsets = {('T', 'T_only'): 1301, ('C', 'C_only'): 1302,
               ('C', 'C_T'): 1303, ('T', 'C_T'): 1304,
               ('C', 'C_invariance'): 1305, ('T', 'T_invariance'): 1306}
    schedules = {'C': {}, 'T': {}}
    for variable, names in evaluation_plan(mode).items():
        for family in names:
            pairs = families[family]
            # Adapt copies for the legacy scheduler; preserve saved pair banks.
            if family.endswith('_invariance'):
                scheduler_pairs = []
                for pair in pairs:
                    if (pair[f'base_{variable}'] != pair[f'source_{variable}']
                            or pair['base_Y'] % 10 != pair['source_Y'] % 10):
                        raise ValueError(f'Invalid invariance donor: {family}')
                    scheduler_pairs.append(dict(
                        pair, pair_type=f'{variable}_only',
                        base_ones_out=int(pair['base_Y']) % 10))
            elif variable == 'T' and family == 'C_T':
                scheduler_pairs = [dict(pair, pair_type='T_only') for pair in pairs]
            else:
                scheduler_pairs = pairs
            schedules[variable][family] = {}
            kinds = ('T',) if variable == 'T' else ('T', 'C')
            for kind in kinds:
                schedules[variable][family][kind] = {}
                for condition in recipient_conditions(method):
                    delta = 10000 if condition == 'different' else 0
                    schedule_seed = seed + 5000 + offsets[(variable, family)] + delta
                    if kind == 'C':
                        schedule_seed += 20000
                    schedule = make_schedule(
                        scheduler_pairs, pool, kind, condition, schedule_seed)
                    if family.endswith('_invariance'):
                        if len(schedule) != len(pairs):
                            raise RuntimeError(f'Incomplete schedule: {family}')
                        for pair, item in zip(pairs, schedule):
                            rec = item['recipient']
                            patched = int(pair[f'base_{kind}'])
                            expected_t = patched if kind == 'T' else rec['T'] - rec['C'] + patched
                            if (item['patched_value'] != patched
                                    or (rec[kind] == patched) != (condition == 'same')
                                    or rec['prompt'] in (pair['base_input'], pair['source_input'])
                                    or rec['ones'] == int(pair['base_Y']) % 10
                                    or item['target_T'] != expected_t
                                    or item['target_Y'] != 10 * expected_t + rec['ones']):
                                raise RuntimeError(f'Invalid {family} {kind} {condition} recipient')
                    schedules[variable][family][kind][condition] = schedule
    return schedules


@torch.no_grad()
def recipient_metrics(model, tokenizer, bank, schedules, prefix, variable,
                      Q_c, c_layer, Q_t, t_layer, W_t, b_t, batch_size, cap):
    result = {}
    layer = t_layer if variable == 'T' else c_layer
    donor = collect_layer_states(model, bank['source_input_ids'],
                                 bank['source_attention_mask'], bank['source_positions'],
                                 layer, batch_size)
    if variable == 'C':
        replay_t = capture_t_after_c(model, bank, donor, Q_c, c_layer, t_layer, batch_size)
    else:
        replay_t = donor
    for condition in schedules['T']:
        t_recipient = make_bank(tokenizer, schedules['T'][condition], prefix)
        result[f'Y_via_T_replay_recipient_{condition}'] = transfer_y(
            model, tokenizer, t_recipient, replay_t, Q_t, t_layer, batch_size, cap)
        if variable == 'C':
            c_recipient = make_bank(tokenizer, schedules['C'][condition], prefix)
            induced_t = capture_t_after_c(model, c_recipient, donor, Q_c, c_layer, t_layer, batch_size)
            t_pred = readout_logits(induced_t, Q_t, W_t, b_t).argmax(dim=-1).detach().cpu()
            t_ok = t_pred == c_recipient['target_t']
            sequences = run_free_generation(model, c_recipient, donor, Q_c, c_layer,
                                            tokenizer, batch_size, cap)
            y_ok, _ = score_sequences(sequences, c_recipient['target_y'], tokenizer)
            result[f'T_after_C_recipient_{condition}'] = float(t_ok.float().mean())
            result[f'Y_after_C_recipient_{condition}'] = float(y_ok.float().mean())
            result[f'Joint_T_Y_after_C_recipient_{condition}'] = float((t_ok & y_ok).float().mean())
    return result


@torch.no_grad()
def evaluate(args, model, tokenizer, families, banks, factual, prefix, schedules, c, t):
    c_cp, c_ro, t_cp, t_ro = load_pair(args, c, t)
    device = next(model.parameters()).device
    Q_c = c_cp['basis'].float().to(device)
    Q_t = t_cp['basis'].float().to(device)
    W_c = c_ro['W_C'].float().to(device)
    b_c = c_ro['b_C'].float().to(device)
    W_t = t_ro['W_T'].float().to(device)
    b_t = t_ro['b_T'].float().to(device)
    bs = args.eval_batch_size
    cap = args.generation_cap
    metrics = {'C': {}, 'T': {}}
    clean = {'C': {}, 'T': {}}
    recipients = {'C': {}, 'T': {}}
    counts = {name: len(pairs) for name, pairs in families.items()}
    for variable, names in evaluation_plan(args.test_pair_mode).items():
        for family in names:
            pair_rows = families[family]
            bank = banks[variable][family]
            fact = factual[variable][family]
            if variable == 'T':
                base, source = clean_readout(model, fact, Q_t, t, W_t, b_t, bs)
                metrics[variable][family] = eval_t_full(
                    model, tokenizer, bank, Q_t, t, W_t, b_t, bs, cap)
            else:
                base, source = clean_readout(model, fact, Q_c, c, W_c, b_c, bs)
                metrics[variable][family] = eval_c_full(
                    model, tokenizer, bank, pair_rows,
                    Q_c, c, W_c, b_c, Q_t, t, W_t, b_t, bs, cap)
            clean[variable][family] = {'base': base, 'source': source}
            if family == 'C_invariance':
                diag, after_acc = clean_t_on_c(
                    model, bank, Q_c, c, Q_t, t, W_t, b_t, bs, pair_rows)
                if abs(after_acc - metrics[variable][family]['T_after_C']) > 1e-6:
                    raise RuntimeError('T_after_C diagnostic does not match evaluator')
                clean[variable][family].update(diag)
            if schedules is not None and family in schedules[variable]:
                recipients[variable][family] = recipient_metrics(
                    model, tokenizer, bank, schedules[variable][family], prefix, variable,
                    Q_c, c, Q_t, t, W_t, b_t, bs, cap)
    if args.test_pair_mode != 'controlled':
        add_sensitive(metrics, counts)
        add_sensitive(clean, counts)
        add_sensitive(recipients, counts)
        counts['C_sensitive'] = counts['C_only'] + counts['C_T']
        counts['T_sensitive'] = counts['T_only'] + counts['C_T']
    main_c = 'C_only' if args.test_pair_mode == 'controlled' else 'C_sensitive'
    main_t = 'T_only' if args.test_pair_mode == 'controlled' else 'T_sensitive'
    return {
        'method': args.method, 'C_layer': c, 'T_layer': t,
        'test_pair_mode': args.test_pair_mode, 'recipient_seed': args.seed,
        'calibration': {'C_cal_iia': float(c_cp['validation_direct_iia']),
                        'T_cal_iia': float(t_cp['validation_iia'])},
        'clean': {'C_base': clean['C'][main_c]['base'], 'C_source': clean['C'][main_c]['source'],
                  'T_base': clean['T'][main_t]['base'], 'T_source': clean['T'][main_t]['source']},
        'clean_by_family': clean, 'pair_counts': counts,
        'metrics': metrics, 'recipient': recipients,
    }


def invariance_recipient_keys(variable, method=None):
    names = ['Y_via_T_replay_recipient']
    if variable == 'C':
        names += ['T_after_C_recipient', 'Y_after_C_recipient',
                  'Joint_T_Y_after_C_recipient']
    return {f'{name}_{condition}' for name in names
            for condition in recipient_conditions(method)}


def missing_invariance_recipients(payload):
    missing = []
    for variable in VARIABLES:
        family = f'{variable}_invariance'
        existing = payload.get('recipient', {}).get(variable, {}).get(family, {})
        if not invariance_recipient_keys(variable, payload.get('method')).issubset(existing):
            missing.append(variable)
    return missing


@torch.no_grad()
def backfill_invariance_recipients(args, model, tokenizer, banks, prefix,
                                   schedules, c, t, payload):
    missing = missing_invariance_recipients(payload)
    if not missing:
        return False
    c_cp, _, t_cp, t_ro = load_pair(args, c, t)
    device = next(model.parameters()).device
    Q_c = c_cp['basis'].float().to(device)
    Q_t = t_cp['basis'].float().to(device)
    W_t = t_ro['W_T'].float().to(device)
    b_t = t_ro['b_T'].float().to(device)
    for variable in missing:
        family = f'{variable}_invariance'
        values = recipient_metrics(
            model, tokenizer, banks[variable][family],
            schedules[variable][family], prefix, variable,
            Q_c, c, Q_t, t, W_t, b_t,
            args.eval_batch_size, args.generation_cap)
        if set(values) != invariance_recipient_keys(variable, args.method):
            raise RuntimeError(f'Incomplete recipient metrics: {family}')
        existing = payload.setdefault('recipient', {}).setdefault(variable, {}).setdefault(family, {})
        # Do not silently overwrite partial results from a different schedule.
        for key, value in values.items():
            if not 0 <= value <= 1:
                raise RuntimeError(f'Invalid recipient accuracy: {key}')
            if key in existing and abs(existing[key] - value) > 1e-6:
                raise RuntimeError(f'Existing recipient metric differs: {family}/{key}')
            existing.setdefault(key, value)
    payload['invariance_recipient_version'] = INVARIANCE_RECIPIENT_VERSION
    payload['invariance_recipient_schedule_sha256'] = digest({
        v: schedules[v][f'{v}_invariance'] for v in VARIABLES})
    return True


def metric_kind(key):
    if 'recipient_' in key:
        return 'recipient'
    if key.startswith('Y_restored_'):
        return 'restoration'
    if key.startswith('Y_via_'):
        return 'mediator'
    return 'correctness'


def reports(out, data_sig):
    summary = []
    all_details = []
    fields = ['C_layer', 'T_layer', 'family', 'intervention', 'dataset', 'metric', 'value', 'n_pairs']
    for path in sorted(out.glob('T_L*__C_L*/metrics.json')):
        p = read_json(path)
        if (digest(p['signature']['data']) != digest(data_sig)
                or p['signature'].get('metric_version') != VERSION):
            continue
        c, t = p['C_layer'], p['T_layer']
        flat = {'method': p['method'], 'C_layer': c, 'T_layer': t,
                'test_pair_mode': p['test_pair_mode'], **p['calibration']}
        for key, value in p['clean'].items():
            flat[f'clean_{key}'] = value
        details = []
        lines = [f'CONFIG: C=L{c} T=L{t}', f'METHOD: {p["method"]}',
                 f'TEST MODE: {p["test_pair_mode"]}']
        for family, n in p['pair_counts'].items():
            flat[f'{family}_n_pairs'] = n
        for variable, names in evaluation_plan(p['test_pair_mode']).items():
            if p['test_pair_mode'] != 'controlled':
                names = names + [f'{variable}_sensitive']
            for family in names:
                n = p['pair_counts'][family]
                # Keep old controlled/sensitive summary prefixes. Only the
                # shared C_T stratum needs a variable qualifier.
                label = f'{family}_{variable}' if family == 'C_T' else family
                lines.append(f'\n=== {family} | do({variable}) (n={n}) ===')
                groups = [('clean', p['clean_by_family'][variable][family]),
                          ('metrics', p['metrics'][variable][family]),
                          ('recipient', p['recipient'][variable].get(family, {}))]
                for group, values in groups:
                    for key, value in values.items():
                        metric = f'clean_{key}' if group == 'clean' else key
                        flat[f'{label}_{metric}'] = value
                        details.append({'C_layer': c, 'T_layer': t,
                                        'family': 'clean' if group == 'clean' else metric_kind(key),
                                        'intervention': variable, 'dataset': family,
                                        'metric': metric, 'value': value, 'n_pairs': n})
                        lines.append(f'{metric} = {value:.6f}')
        write_csv(path.parent / 'eval_faithfulness.csv', details, fields)
        (path.parent / 'eval_faithfulness.txt').write_text('\n'.join(lines) + '\n')
        summary.append(flat)
        all_details.extend(details)
    summary.sort(key=lambda row: (row['T_layer'], row['C_layer']))
    if summary:
        columns = list(dict.fromkeys(key for row in summary for key in row))
        write_csv(out / 'config_summary.csv', summary, columns)
        write_csv(out / 'all_config_metrics.csv', all_details, fields)
    return len(summary)


def main(argv=None, *, loaded=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--method', choices=['standard', 'gradual', *MASK_EVAL_METHODS], required=True)
    parser.add_argument('--result-dir', required=True)
    parser.add_argument('--selection', default=None)
    parser.add_argument('--data-dir', default='addition_controlled_data')
    parser.add_argument('--cache-dir', default='addition_filtered_cache')
    parser.add_argument('--test-pair-mode', choices=['controlled', 'sensitive', 'both', 'all'], default='all',
                        help='all includes controlled, sensitive and same-ones invariance; both is the legacy alias for sensitive')
    parser.add_argument('--invariance-size', type=int, default=400)
    parser.add_argument('--invariance-cache', default='results_addition_invariance_same_ones')
    parser.add_argument('--eval-batch-size', type=int, default=32)
    parser.add_argument('--max-new-tokens', type=int, default=4)
    parser.add_argument('--generation-cap', type=int, default=8)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--skip-recipient', action='store_true')
    parser.add_argument('--force', action='store_true')
    parser.add_argument('--force-rebuild-cache', action='store_true')
    parser.add_argument('--list-only', action='store_true')
    args = parser.parse_args(argv)
    if args.invariance_size < 1:
        parser.error('--invariance-size must be positive')
    if args.test_pair_mode == 'both':
        args.test_pair_mode = 'sensitive'
    root = Path(args.result_dir)
    selection_path = Path(args.selection) if args.selection else root / (
        TRAINING_SELECTION_NAME if args.method == 'gradual' else f'selected_layers_{args.method}.json')
    selection = read_json(selection_path)
    allowed = ('standard', 'gradual') if args.method == 'gradual' else (args.method,)
    if selection.get('method') not in allowed:
        raise ValueError(f'Incompatible selection for {args.method}')
    if args.method in MASK_EVAL_METHODS and args.seed not in selection['seeds']:
        raise ValueError('Seed was not included in CAL selection')
    pairs = sorted({(int(x['C_layer']), int(x['T_layer'])) for x in selection['pairs']},
                   key=lambda x: (x[1], x[0]))
    if not pairs or any(c < 0 or c >= t for c, t in pairs):
        raise ValueError('Expected nonempty C<T selection')
    if args.list_only:
        for c, t in pairs:
            print(f'C{c} -> T{t}')
        print(f'{len(pairs)} configurations; TEST mode={args.test_pair_mode}')
        return
    # Do not gate evaluation on the training manifest.
    model, tokenizer = loaded if loaded is not None else load_gemma_model(args.device)
    model.eval()
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = 'left'
    rows = load_addition_rows(model, tokenizer, args.data_dir, args.cache_dir,
                              args.eval_batch_size, args.max_new_tokens, args.force_rebuild_cache)
    data_sig = dataset_signature(model, args.data_dir, args.cache_dir, args.max_new_tokens)
    settings = profile_settings(data_sig, seed=args.seed, eval_batch_size=args.eval_batch_size,
                                max_new_tokens=args.max_new_tokens, generation_cap=args.generation_cap,
                                recipient_version=1)
    settings.update(metric_version=VERSION, test_pair_mode=args.test_pair_mode,
                    include_recipient=not args.skip_recipient)
    if args.method in MASK_EVAL_METHODS:
        settings['recipient_conditions'] = list(recipient_conditions(args.method))
    inv_pairs = None
    if args.test_pair_mode == 'all':
        prefix = get_answer_prefix_ids(tokenizer)
        inv_pairs = invariance_rows(args, model, tokenizer, prefix)
        settings['invariance_policy'] = 'same_target_variable_and_ones'
        settings['invariance_size'] = args.invariance_size
        settings['invariance_pairs_sha256'] = digest(inv_pairs)
    families, banks, factual, prefix = prepare_banks(tokenizer, rows['test'], args.test_pair_mode, inv_pairs)
    settings['test_pairs_sha256'] = digest(families)
    settings['pair_types'] = list(families)
    settings['layer_pairs'] = [[c, t] for c, t in pairs]
    # Explicit new namespace; never write into an old sensitive-only profile.
    out = root / f'eval_configs_all_{digest(settings)[:16]}'
    out.mkdir(parents=True, exist_ok=True)
    settings_path = out / 'settings.json'
    if settings_path.exists() and digest(read_json(settings_path)) != digest(settings):
        raise RuntimeError(f'Profile settings mismatch: {out}')
    write_json(settings_path, settings)
    write_json(out / 'test_pairs.json', families)
    print(f'[TEST] {out} | ' + ', '.join(f'{k}={len(v)}' for k, v in families.items()), flush=True)
    schedules = None
    for index, (c, t) in enumerate(pairs, 1):
        c_paths, t_paths = get_paths(args, c, t)
        signature = evaluation_signature(args.method, c, t, [*c_paths, *t_paths], data_sig, args.generation_cap)
        signature.update(metric_version=VERSION, test_pair_mode=args.test_pair_mode,
                         seed=args.seed, include_recipient=not args.skip_recipient,
                         test_pairs_sha256=settings['test_pairs_sha256'],
                         profile_sha256=digest(settings))
        output = out / f'T_L{t}__C_L{c}' / 'metrics.json'
        if output.exists() and not args.force:
            previous = read_json(output)
            if digest(previous.get('signature')) == digest(signature):
                if (args.test_pair_mode == 'all' and not args.skip_recipient
                        and missing_invariance_recipients(previous)):
                    if schedules is None:
                        schedules = schedules_for(families, rows['test'], args.seed, args.test_pair_mode, args.method)
                    print(f'[backfill invariance recipient {index}/{len(pairs)}] C{c}->T{t}', flush=True)
                    backfill_invariance_recipients(
                        args, model, tokenizer, banks, prefix, schedules, c, t, previous)
                    write_json(output, previous)
                    reports(out, data_sig)
                else:
                    print(f'[cached {index}/{len(pairs)}] C{c}->T{t}', flush=True)
                continue
            raise RuntimeError(f'Incompatible cached metrics: {output}; use --force to recompute')
        if schedules is None and not args.skip_recipient:
            schedules = schedules_for(families, rows['test'], args.seed, args.test_pair_mode, args.method)
        print(f'[evaluate {index}/{len(pairs)}] C{c}->T{t}', flush=True)
        payload = evaluate(args, model, tokenizer, families, banks, factual, prefix, schedules, c, t)
        payload['signature'] = signature
        if args.test_pair_mode == 'all' and not args.skip_recipient:
            if missing_invariance_recipients(payload):
                raise RuntimeError('Missing invariance recipient metrics')
            payload['invariance_recipient_version'] = INVARIANCE_RECIPIENT_VERSION
            payload['invariance_recipient_schedule_sha256'] = digest({
                v: schedules[v][f'{v}_invariance'] for v in VARIABLES})
        write_json(output, payload)
        reports(out, data_sig)
    count = reports(out, data_sig)
    print(f'[saved] {out}/config_summary.csv ({count} configurations)', flush=True)


if __name__ == '__main__':
    main()
