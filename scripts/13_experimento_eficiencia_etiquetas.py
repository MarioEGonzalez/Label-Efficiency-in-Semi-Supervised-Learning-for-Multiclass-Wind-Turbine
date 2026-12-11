"""Evaluate supervised and semi-supervised learning with limited labels."""


import argparse
import csv
import hashlib
import json
import os
import platform
import sys
import time
import traceback
import warnings
from collections import Counter
from pathlib import Path

import numpy as np
import sklearn
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.feature_selection import f_classif
from sklearn.metrics import (accuracy_score, balanced_accuracy_score,
                             confusion_matrix, f1_score, precision_score,
                             recall_score)
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.semi_supervised import LabelSpreading

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / '03_representaciones' / '01_welch_psd' / '03_welch_psd_2080.npz'
OLD_PARTITIONS = ROOT / '04_particiones' / '07_particiones_5folds.npz'
OUT = ROOT / '06_eficiencia_etiquetas'
SEED = 20261109
N_FOLDS = 5
TOP_K = 1024  
BUDGETS = (12, 16, 20)
CLASS_NAMES = ('Healthy', 'Fault1', 'Fault2', 'Fault3', 'Fault4')



QUOTAS = {12: (8, 1, 1, 1, 1),
          16: (11, 2, 1, 1, 1),
          20: (12, 2, 2, 2, 2)}
ET_GRID = ({'max_features': 'sqrt', 'min_samples_leaf': 1},
           {'max_features': 'sqrt', 'min_samples_leaf': 2},
           {'max_features': 0.5, 'min_samples_leaf': 1})
ST_THRESHOLDS = (0.80, 0.95)
LS_GRID = ({'n_neighbors': 7, 'alpha': 0.2},
           {'n_neighbors': 15, 'alpha': 0.2},
           {'n_neighbors': 7, 'alpha': 0.8},
           {'n_neighbors': 15, 'alpha': 0.8})
MAX_PSEUDO_ROUNDS = 5


def check(ok, message):
    if not bool(ok):
        raise RuntimeError(message)


def digest(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def atomic_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    with open(tmp, 'w', encoding='utf-8') as f:
        json.dump(value, f, indent=2, ensure_ascii=False, allow_nan=False)
    os.replace(tmp, path)


def atomic_npz(path, **arrays):
    tmp = path.with_suffix('.tmp')
    with open(tmp, 'wb') as f:
        np.savez_compressed(f, **arrays)
    os.replace(tmp, path)


def resources():
    result = {'cpu_logical': os.cpu_count(), 'python': sys.version.split()[0],
              'scikit_learn': sklearn.__version__, 'platform': platform.platform(),
              'gpu_used': False, 'gpu_note': 'scikit-learn uses CPU; GPU is not used'}
    try:
        import psutil
        result['rss_mib'] = round(psutil.Process().memory_info().rss / 2**20, 2)
        result['system_ram_percent'] = psutil.virtual_memory().percent
    except ImportError:
        pass
    return result


def load_data():
    check(SOURCE.is_file(), f'Missing matriz Welch: {SOURCE}')
    with np.load(SOURCE, allow_pickle=False) as data:
        check({'X_welch', 'y_windows', 'group_ids', 'window_id'} <= set(data.files),
              'Welch data missing required variables')
        X = data['X_welch'].astype(np.float32)
        y = data['y_windows'].astype(np.int8)
        g = data['group_ids'].astype(np.int32)
        wid = data['window_id'].astype(np.int32)
        names = data['file_names'].astype(str) if 'file_names' in data.files else None
    check(X.shape == (2080, 6168), f'Forma Welch erronea: {X.shape}')
    check(y.shape == g.shape == wid.shape == (2080,), 'Metadatos incompatibles')
    check(np.array_equal(wid, np.arange(2080)), 'Incorrect window order')
    check(np.isfinite(X).all(), 'Caracteristicas NaN/Inf')
    gids = np.unique(g)
    check(len(gids) == 65, 'No hay 65 acquisitions')
    exp_y = []
    for group in gids:
        mask = g == group
        check(mask.sum() == 32, f'Acquisition {group}: does not have 32 windows')
        unique = np.unique(y[mask])
        check(len(unique) == 1, f'Acquisition {group}: inconsistent labels')
        exp_y.append(int(unique[0]))
    exp_y = np.array(exp_y, dtype=np.int8)
    check(np.array_equal(np.bincount(exp_y, minlength=5), [45, 5, 5, 5, 5]),
          'Incorrect original class distribution')
    return X, y, g, gids, exp_y, names


def build_folds(gids, exp_y):
    outer = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    for fold, (outer_pos, test_pos) in enumerate(outer.split(gids, exp_y), 1):
        outer_ids, test_ids = gids[outer_pos], gids[test_pos]
        lookup = dict(zip(map(int, gids), map(int, exp_y)))
        inner_y = np.array([lookup[int(x)] for x in outer_ids])
        inner = StratifiedKFold(n_splits=4, shuffle=True,
                               random_state=SEED + fold)
        train_pos, val_pos = next(inner.split(outer_ids, inner_y))
        train_ids, val_ids = outer_ids[train_pos], outer_ids[val_pos]
        sets = list(map(lambda x: set(map(int, x)),
                        (train_ids, val_ids, test_ids)))
        check(len(set.union(*sets)) == 65 and not any(sets[i] & sets[j]
              for i, j in ((0, 1), (0, 2), (1, 2))), 'Fuga de grupos')
        for ids, expected in ((train_ids, [27, 3, 3, 3, 3]),
                              (val_ids, [9, 1, 1, 1, 1]),
                              (test_ids, [9, 1, 1, 1, 1])):
            counts = np.bincount([lookup[int(x)] for x in ids], minlength=5)
            check(np.array_equal(counts, expected),
                  f'Fold {fold}: distribucion no esperada: {counts}')
        yield fold, train_ids, val_ids, test_ids, lookup


def nested_budgets(train_ids, lookup, fold):
    rng = np.random.default_rng(SEED + fold * 100)
    pools = {c: rng.permutation([int(g) for g in train_ids
                                if lookup[int(g)] == c]) for c in range(5)}
    result = {}
    for budget in BUDGETS:
        quotas = QUOTAS[budget]
        check(sum(quotas) == budget, 'Cuotas invalidas')
        check(all(quotas[c] <= len(pools[c]) for c in range(5)),
              'Acquisitions are missing from a class')
        labeled = np.sort(np.concatenate([pools[c][:quotas[c]]
                                          for c in range(5)]))
        unlabeled = np.sort(np.setdiff1d(train_ids, labeled))
        check(len(labeled) == budget and len(unlabeled) == 39 - budget,
              'Tamanos L/U invalidos')
        result[budget] = (labeled, unlabeled)
    check(all(set(result[a][0]) < set(result[b][0])
              for a, b in ((12, 16), (16, 20))),
          'Budgets are not strictly nested')
    return result


def audit_old_partitions(folds):
    if not OLD_PARTITIONS.exists():
        return 'No existen particiones historicas; se regeneran deterministamente'
    with np.load(OLD_PARTITIONS, allow_pickle=False) as a:
        for fold, train, val, test, _ in folds:
            for key, expected in (('train', train), ('val', val), ('test', test)):
                item = f'fold_{fold:02d}_{key}_experiment_ids'
                check(item in a.files, f'Historical partitions missing {item}')
                check(np.array_equal(np.sort(a[item]), np.sort(expected)),
                      f'Particiones historicas difieren: {item}')
    return 'Historical external partitions match; outdated budgets are not reused'


def audit_folders():
    return {f'{i:02d}': {'exists': (ROOT / folder).is_dir(),
                         'location': str(ROOT / folder)}
            for i, folder in ((1, '01_dataset_npz'), (2, '02_ventanas'),
                              (3, '03_representaciones'),
                              (4, '04_particiones'), (5, '05_seleccion_topk'))}


def metrics(y_true, y_pred):
    return {'macro_f1': float(f1_score(y_true, y_pred, labels=list(range(5)),
                                        average='macro', zero_division=0)),
            'balanced_accuracy': float(balanced_accuracy_score(y_true, y_pred)),
            'accuracy': float(accuracy_score(y_true, y_pred)),
            'macro_precision': float(precision_score(y_true, y_pred,
                                      labels=list(range(5)), average='macro',
                                      zero_division=0)),
            'macro_recall': float(recall_score(y_true, y_pred,
                                   labels=list(range(5)), average='macro',
                                   zero_division=0))}


def aggregate(y, g, probabilities):
    
    ids = np.unique(g)
    expected, predicted = [], []
    for group in ids:
        mask = g == group
        check(len(np.unique(y[mask])) == 1, 'Group contains multiple classes')
        expected.append(int(y[mask][0]))
        predicted.append(int(np.argmax(probabilities[mask].mean(axis=0))))
    return ids, np.array(expected), np.array(predicted)


def et_model(params, seed):
    return ExtraTreesClassifier(n_estimators=300, n_jobs=4,
                                class_weight='balanced', random_state=seed,
                                **params)


def aligned_prob(model, X):
    p = model.predict_proba(X)
    result = np.zeros((len(X), 5), dtype=np.float64)
    result[:, np.asarray(model.classes_, dtype=int)] = p
    return result


def select_pseudo_group(prob, groups, threshold):
    """Accept an entire acquisition only if its mean confidence exceeds the threshold."""
    chosen = {}
    for group in np.unique(groups):
        mask = groups == group
        mean_p = prob[mask].mean(axis=0)
        label = int(np.argmax(mean_p))
        if mean_p[label] >= threshold:
            chosen[int(group)] = label
    return chosen


def self_train(XL, yL, XU, gU, params, threshold, seed):
    model = et_model(params, seed)
    train_X, train_y = XL.copy(), yL.copy()
    remaining = np.ones(len(XU), dtype=bool)
    for rnd in range(MAX_PSEUDO_ROUNDS):
        model.fit(train_X, train_y)
        if not remaining.any():
            break
        indexes = np.flatnonzero(remaining)
        p = aligned_prob(model, XU[indexes])
        selected = select_pseudo_group(p, gU[indexes], threshold)
        if not selected:
            break
        pick = np.isin(gU[indexes], list(selected))
        idx = indexes[pick]
        labels = np.array([selected[int(v)] for v in gU[idx]], dtype=np.int8)
        train_X = np.concatenate([train_X, XU[idx]])
        train_y = np.concatenate([train_y, labels])
        remaining[idx] = False
    model.fit(train_X, train_y)
    return lambda A: aligned_prob(model, A)


def tri_train(XL, yL, gL, XU, gU, params, threshold, seed):
    """Tri-training ADAPTADO: bootstrap por adquisicion, acuerdo entre pares.

    Este no es el algoritmo canonico de Zhou y Li; aplica un filtro adicional
    de confianza y rondas limitadas. Debe reportarse como variante adaptada.
    """
    rng = np.random.default_rng(seed)
    labeled_groups = np.unique(gL)
    models = [et_model(params, seed + k) for k in range(3)]
    datasets = []
    for _ in range(3):
        boot = rng.choice(labeled_groups, size=len(labeled_groups), replace=True)
        idx = np.concatenate([np.flatnonzero(gL == gg) for gg in boot])
        yy = yL[idx]
        
        if len(np.unique(yy)) < 5:
            idx = np.concatenate([idx, np.arange(len(yL))])
        datasets.append((XL[idx], yL[idx]))
    assigned = [set() for _ in range(3)]
    for _ in range(MAX_PSEUDO_ROUNDS):
        for m, (xx, yy) in zip(models, datasets):
            m.fit(xx, yy)
        votes = [aligned_prob(m, XU) for m in models]
        changed = False
        for i in range(3):
            a, b = [k for k in range(3) if k != i]
            agreed = {}
            for group in np.unique(gU):
                if int(group) in assigned[i]:
                    continue
                mask = gU == group
                pa, pb = votes[a][mask].mean(axis=0), votes[b][mask].mean(axis=0)
                ca, cb = int(np.argmax(pa)), int(np.argmax(pb))
                if ca == cb and min(pa[ca], pb[cb]) >= threshold:
                    agreed[int(group)] = ca
            if agreed:
                idx = np.flatnonzero(np.isin(gU, list(agreed)))
                pseudo = np.array([agreed[int(g)] for g in gU[idx]], dtype=np.int8)
                xx, yy = datasets[i]
                datasets[i] = (np.concatenate([xx, XU[idx]]),
                               np.concatenate([yy, pseudo]))
                assigned[i].update(agreed)
                changed = True
        if not changed:
            break
    for m, (xx, yy) in zip(models, datasets):
        m.fit(xx, yy)
    return lambda A: np.mean([aligned_prob(m, A) for m in models], axis=0)


def fit_method(method, cfg, X, y, groups, labeled_idx, unlabeled_idx, seed):
    XL, yL, gL = X[labeled_idx], y[labeled_idx], groups[labeled_idx]
    XU, gU = X[unlabeled_idx], groups[unlabeled_idx]
    if method == 'extratrees':
        model = et_model(cfg['et'], seed).fit(XL, yL)
        return lambda A: aligned_prob(model, A)
    if method == 'self_training':
        return self_train(XL, yL, XU, gU, cfg['et'], cfg['threshold'], seed)
    if method == 'label_spreading':
        model = LabelSpreading(kernel='knn', max_iter=30,
                               n_neighbors=cfg['n_neighbors'],
                               alpha=cfg['alpha'], n_jobs=4)
        
        all_X = np.concatenate([XL, XU])
        all_y = np.concatenate([yL, np.full(len(XU), -1, dtype=np.int8)])
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', category=UserWarning)
            model.fit(all_X, all_y)
        return lambda A: aligned_prob(model, A)
    if method == 'tri_training':
        return tri_train(XL, yL, gL, XU, gU, cfg['et'],
                         cfg['threshold'], seed)
    raise ValueError(method)


def configs_for(method):
    if method == 'extratrees':
        return [{'et': p} for p in ET_GRID]
    if method == 'label_spreading':
        return list(LS_GRID)
    return [{'et': p, 'threshold': t}
            for p in ET_GRID for t in ST_THRESHOLDS]


def run_job(method, cfg, fold, budget, X, y, g, indices, data_hash, fold_dir):
    label_idx, unlabel_idx, val_idx, test_idx = indices
    cfg_text = json.dumps(cfg, sort_keys=True)
    job_hash = hashlib.sha256(f'{method}|{fold}|{budget}|{cfg_text}|{data_hash}|{TOP_K}'.encode()).hexdigest()[:16]
    path = fold_dir / f'{method}_{job_hash}.json'
    if path.exists():
        with open(path, encoding='utf-8') as f:
            old = json.load(f)
        if old.get('status') == 'completed' and old.get('config') == cfg:
            return old
        raise RuntimeError(f'Partial or incompatible result: {path}')
    seed = SEED + 10000 * fold + 100 * budget + int(job_hash[:6], 16) % 100
    t0 = time.perf_counter()
    predict = fit_method(method, cfg, X, y, g, label_idx, unlabel_idx, seed)
    prob = predict(X[val_idx])
    ids, yt, yp = aggregate(y[val_idx], g[val_idx], prob)
    score = metrics(yt, yp)
    result = {'status': 'completed', 'model': method, 'config': cfg,
              'fold': fold, 'budget': budget, 'seed': seed,
              'validation': score, 'n_val_experiments': len(ids),
              'seconds': round(time.perf_counter() - t0, 3),
              'resources': resources(), 'data_sha256': data_hash}
    atomic_json(path, result)
    return result


def save_table(path, rows):
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def evaluate_final(method, best, fold, budget, X, y, g,
                   indices, data_hash, fold_dir):
    label_idx, unlabel_idx, val_idx, test_idx = indices
    
    filename = fold_dir / f'FINAL_{method}_p{budget}.npz'
    report_path = fold_dir / f'FINAL_{method}_p{budget}.json'
    if filename.exists() and report_path.exists():
        with open(report_path, encoding='utf-8') as f:
            report = json.load(f)
        check(report.get('data_sha256') == data_hash and
              report.get('selected_config') == best['config'],
              'Incompatible previous final result')
        check(report.get('prediction_sha256') == digest(filename),
              'Predicciones finales corruptas')
        return report
    check(not filename.exists() and not report_path.exists(),
          'Partial final result; manual audit required')
    t0 = time.perf_counter()
    predict = fit_method(method, best['config'], X, y, g, label_idx,
                         unlabel_idx, int(best['seed']))
    prob = predict(X[test_idx])
    ids, yt, yp = aggregate(y[test_idx], g[test_idx], prob)
    window_pred = prob.argmax(axis=1)
    report = {'fold': fold, 'budget': budget, 'method': method,
              'selected_config': best['config'], 'seed': best['seed'],
              'validation_macro_f1': best['validation']['macro_f1'],
              'test_acquisition': metrics(yt, yp),
              'test_window': metrics(y[test_idx], window_pred),
              'confusion_matrix': confusion_matrix(yt, yp, labels=range(5)).tolist(),
              'test_experiments': len(ids), 'test_windows': len(test_idx),
              'seconds_final_fit_and_test': round(time.perf_counter()-t0, 3),
              'resources': resources(), 'data_sha256': data_hash}
    atomic_npz(filename, test_experiment_ids=ids, y_true=yt, y_pred=yp,
               test_window_indices=test_idx, window_true=y[test_idx],
               window_pred=window_pred, probabilities=prob)
    report['prediction_sha256'] = digest(filename)
    atomic_json(report_path, report)
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--audit-only', action='store_true')
    args, unknown = parser.parse_known_args()
    if unknown:
        raise ValueError(f'Argumentos no reconocidos: {unknown}')
    started = time.perf_counter()
    OUT.mkdir(parents=True, exist_ok=True)
    X, y, g, gids, exp_y, _ = load_data()
    folds = list(build_folds(gids, exp_y))
    historical = audit_old_partitions(folds)
    data_hash = digest(SOURCE)
    assignments = []
    for fold, train_ids, val_ids, test_ids, lookup in folds:
        for budget, (L, U) in nested_budgets(train_ids, lookup, fold).items():
            for label, ids in (('labeled', L), ('unlabeled', U),
                               ('validation', val_ids), ('test', test_ids)):
                for eid in ids:
                    assignments.append({'fold': fold, 'budget': budget,
                                        'partition': label,
                                        'experiment_id': int(eid),
                                        'class_id': lookup[int(eid)]})
    audit = {'source': str(SOURCE), 'source_sha256': data_hash,
             'root': str(ROOT), 'folders': audit_folders(),
             'historical_partitions': historical, 'n_folds': len(folds),
             'budgets': list(BUDGETS), 'class_quotas': QUOTAS,
             'top_k': TOP_K, 'groups': len(gids), 'windows': len(y),
             'labels_used_for_budget_generation':
                 'simulation only: withheld from classifiers for U',
             'validation_labels_per_fold': 13,
             'total_label_cost_if_validation_counted':
                 {str(b): b+13 for b in BUDGETS},
             'note': 'Validation and test data are not used to fit ANOVA/StandardScaler.'}
    atomic_json(OUT / 'auditoria.json', audit)
    save_table(OUT / 'asignaciones.csv', assignments)
    print('AUDIT OK | 65 experimentos | 2080 windows |', historical, flush=True)
    if args.audit_only:
        print('AUDIT ONLY | tiempo %.2f s' % (time.perf_counter()-started))
        return
    rows = []
    predictions = {}
    for fold, train_ids, val_ids, test_ids, lookup in folds:
        for budget, (L, U) in nested_budgets(train_ids, lookup, fold).items():
            t0 = time.perf_counter()
            label_idx = np.flatnonzero(np.isin(g, L))
            unlabel_idx = np.flatnonzero(np.isin(g, U))
            val_idx = np.flatnonzero(np.isin(g, val_ids))
            test_idx = np.flatnonzero(np.isin(g, test_ids))
            check((len(label_idx), len(unlabel_idx), len(val_idx), len(test_idx)) ==
                  (budget*32, (39-budget)*32, 416, 416), 'Indices no concuerdan')
            
            with warnings.catch_warnings():
                warnings.simplefilter('ignore', RuntimeWarning)
                scores, _ = f_classif(X[label_idx], y[label_idx])
            scores = np.nan_to_num(scores, nan=0, posinf=1e300, neginf=0)
            ranking = np.lexsort((np.arange(X.shape[1]), -scores))[:TOP_K]
            scaler = StandardScaler().fit(X[label_idx][:, ranking])
            XX = scaler.transform(X[:, ranking]).astype(np.float32)
            check(np.isfinite(XX).all(), 'Escalado no finito')
            fold_dir = OUT / f'fold_{fold:02d}' / f'etiquetadas_{budget:02d}'
            fold_dir.mkdir(parents=True, exist_ok=True)
            pre_file = fold_dir / 'preprocesamiento.npz'
            if pre_file.exists():
                with np.load(pre_file, allow_pickle=False) as p:
                    check(np.array_equal(p['feature_indices'], ranking),
                          'Ranking previo incompatible')
                    check(np.array_equal(p['scaler_mean'], scaler.mean_),
                          'Escalado previo incompatible')
            else:
                atomic_npz(pre_file, feature_indices=ranking,
                           scaler_mean=scaler.mean_, scaler_scale=scaler.scale_,
                           labeled_experiment_ids=L, unlabeled_experiment_ids=U,
                           validation_experiment_ids=val_ids,
                           test_experiment_ids=test_ids)
            indices = (label_idx, unlabel_idx, val_idx, test_idx)
            for method in ('extratrees', 'self_training', 'label_spreading',
                           'tri_training'):
                trials = []
                for cfg in configs_for(method):
                    trials.append(run_job(method, cfg, fold, budget, XX, y, g,
                                          indices, data_hash, fold_dir))
                
                
                best = max(enumerate(trials), key=lambda item:
                           (item[1]['validation']['macro_f1'],
                            item[1]['validation']['accuracy'],
                            -item[1]['seconds'], -item[0]))[1]
                report = evaluate_final(method, best, fold, budget, XX, y, g,
                                        indices, data_hash, fold_dir)
                rows.append({'fold': fold, 'budget': budget, 'method': method,
                             'test_macro_f1': report['test_acquisition']['macro_f1'],
                             'test_balanced_accuracy': report['test_acquisition']['balanced_accuracy'],
                             'test_accuracy': report['test_acquisition']['accuracy'],
                             'test_macro_precision': report['test_acquisition']['macro_precision'],
                             'test_macro_recall': report['test_acquisition']['macro_recall'],
                             'test_window_macro_f1': report['test_window']['macro_f1'],
                             'validation_macro_f1': report['validation_macro_f1'],
                             'seconds_final': report['seconds_final_fit_and_test']})
                with np.load(fold_dir / f'FINAL_{method}_p{budget}.npz',
                             allow_pickle=False) as p:
                    predictions[(fold, budget, method)] = {
                        int(k): (int(a), int(b)) for k, a, b in zip(
                            p['test_experiment_ids'], p['y_true'], p['y_pred'])}
                print(f'Fold {fold} | L={budget} | {method} | '
                      f"F1={report['test_acquisition']['macro_f1']:.4f}", flush=True)
            print(f'Fold {fold} | L={budget} completo en '
                  f'{time.perf_counter()-t0:.1f} s', flush=True)
            save_table(OUT / 'resultados_por_fold.csv', rows)
    differences = []
    for b in BUDGETS:
        for method in ('self_training', 'label_spreading', 'tri_training'):
            diffs = []
            for fold in range(1, 6):
                current = next(r for r in rows if r['fold']==fold and
                               r['budget']==b and r['method']==method)
                baseline = next(r for r in rows if r['fold']==fold and
                                r['budget']==b and r['method']=='extratrees')
                delta = current['test_macro_f1'] - baseline['test_macro_f1']
                diffs.append(delta)
                differences.append({'fold': fold, 'budget': b, 'method': method,
                                    'delta_macro_f1': delta})
            print(f'Paired comparison L={b} {method}: '
                  f'delta F1 medio = {np.mean(diffs):+.4f}', flush=True)
    save_table(OUT / 'diferencias_pareadas.csv', differences)
    summary = []
    for budget in BUDGETS:
        for method in ('extratrees', 'self_training', 'label_spreading', 'tri_training'):
            subset = [r for r in rows if r['budget']==budget and r['method']==method]
            values = np.array([r['test_macro_f1'] for r in subset])
            
            combined = [predictions[(fold, budget, method)] for fold in range(1,6)]
            check(len(set().union(*(set(v) for v in combined))) == 65,
                  'Missing OOF acquisitions')
            check(sum(len(v) for v in combined)==65, 'Test repetido en folds')
            flat = {k:v for d in combined for k,v in d.items()}
            ytrue, ypred = zip(*(flat[k] for k in sorted(flat)))
            agg = metrics(np.array(ytrue), np.array(ypred))
            summary.append({'budget': budget, 'method': method,
                            'fold_mean_macro_f1': float(values.mean()),
                            'fold_sd_macro_f1': float(values.std(ddof=1)),
                            'oof_macro_f1': agg['macro_f1'],
                            'oof_accuracy': agg['accuracy'],
                            'oof_balanced_accuracy': agg['balanced_accuracy']})
    save_table(OUT / 'resumen_oof.csv', summary)
    atomic_json(OUT / 'manifest_final.json', {
        'status': 'completed', 'elapsed_seconds': round(time.perf_counter()-started, 2),
        'source_sha256': data_hash, 'run_environment': resources(),
        'top_k': TOP_K, 'folds': 5, 'budgets': list(BUDGETS),
        'methods': ['extratrees','self_training','label_spreading','tri_training'],
        'validation_label_cost_not_included_in_training_budget': True,
        'limitation': 'Test ya examinado en trabajo historico; tri-training adaptado'})
    print(f'FINALIZADO: {time.perf_counter()-started:.1f} s')
    print('Results:', OUT)


if __name__ == '__main__':
    main()
