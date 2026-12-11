"""Evaluate healthy-versus-fault label allocation."""


import argparse
import csv
import hashlib
import json
import os
import platform
import time
import warnings
from pathlib import Path

import numpy as np
import sklearn
from sklearn.feature_selection import f_classif
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

ROOT = Path(__file__).resolve().parents[1]
SOURCE_CANDIDATES = (
    ROOT / '03_representaciones' / '01_welch_psd' / '03_welch_psd_2080.npz',
    ROOT /
    '03_representaciones' / '01_welch_psd' / '03_welch_psd_2080.npz',
)
SOURCE = next((p for p in SOURCE_CANDIDATES if p.is_file()), SOURCE_CANDIDATES[0])
OUT = ROOT / '21_sensibilidad_etiquetas_sanas_fallas'
SEEDS = (11, 22, 33, 44, 55)
OUTER_SPLIT_SEED = 20261109  
SCENARIOS = {
    'A_21H_1F': (21, 1, 1, 1, 1),
    'B_17H_2F': (17, 2, 2, 2, 2),
    'C_13H_3F': (13, 3, 3, 3, 3),
}
METHODS = ('svm_rbf', 'svm_self_training')
K = 1024
MAX_PSEUDO_ROUNDS = 4
VERSION = '21_class_label_composition_fixed_hyperparams_v1_20261208'


def check(condition, message):
    if not bool(condition):
        raise RuntimeError(message)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for piece in iter(lambda: f.read(4 * 1024 * 1024), b''):
            h.update(piece)
    return h.hexdigest()


def save_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + '.tmp')
    temp.write_text(json.dumps(obj, indent=2, ensure_ascii=False,
                               allow_nan=False), encoding='utf-8')
    os.replace(temp, path)


def save_npz(path, **arrays):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + '.tmp')
    with open(temp, 'wb') as f:
        np.savez_compressed(f, **arrays)
    os.replace(temp, path)


def save_csv(path, rows):
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + '.tmp')
    with open(temp, 'w', newline='', encoding='utf-8-sig') as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        wr.writeheader()
        wr.writerows(rows)
    os.replace(temp, path)


def load_dataset(path, quick=False):
    check(path.is_file(), f'Welch dataset not found: {path}')
    with np.load(path, allow_pickle=False) as z:
        needed = {'X_welch', 'y_windows', 'group_ids', 'window_id'}
        check(needed.issubset(z.files), f'Claves faltantes: {needed-set(z.files)}')
        X = np.asarray(z['X_welch'], dtype=np.float32)
        y = np.asarray(z['y_windows'], dtype=np.int8)
        groups = np.asarray(z['group_ids'], dtype=np.int32)
        wid = np.asarray(z['window_id'])
    check(X.shape == (2080, 6168), f'Forma inesperada: {X.shape}')
    check(y.shape == groups.shape == wid.shape == (2080,), 'Metadatos incongruentes')
    check(np.array_equal(wid, np.arange(2080)), 'window_id inesperado')
    check(np.isfinite(X).all(), 'Non-finite features')
    ids = np.unique(groups)
    check(len(ids) == 65, 'Acquisition count differs from 65')
    truth = {}
    for gid in ids:
        mask = groups == gid
        check(mask.sum() == 32, f'Acquisition {gid}: does not have 32 windows')
        values = np.unique(y[mask])
        check(len(values) == 1, f'Acquisition {gid}: inconsistent labels')
        truth[int(gid)] = int(values[0])
    counts = np.bincount([truth[int(i)] for i in ids], minlength=5)
    check(np.array_equal(counts, [45, 5, 5, 5, 5]), f'Incorrect class counts: {counts}')
    return X, y, groups, ids, truth


def external_splits(ids, truth):
    labels = np.array([truth[int(g)] for g in ids], dtype=int)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=OUTER_SPLIT_SEED)
    for fold, (idx_dev, idx_test) in enumerate(skf.split(ids, labels), 1):
        dev, test = np.sort(ids[idx_dev]), np.sort(ids[idx_test])
        check(len(dev) == 52 and len(test) == 13, 'Incorrect fold')
        check(np.array_equal(np.bincount([truth[int(g)] for g in dev],minlength=5),
                             [36, 4, 4, 4, 4]), 'Composicion de desarrollo')
        check(np.array_equal(np.bincount([truth[int(g)] for g in test],minlength=5),
                             [9, 1, 1, 1, 1]), 'Composicion test')
        yield fold, dev, test


def select_scenarios(dev, truth, seed, fold):
    
    rng = np.random.default_rng(seed * 100000 + fold)
    pools = {c: rng.permutation([int(g) for g in dev if truth[int(g)] == c])
             for c in range(5)}
    selected = {}
    for name, quota in SCENARIOS.items():
        L = np.sort(np.concatenate([pools[c][:quota[c]] for c in range(5)])).astype(np.int32)
        U = np.setdiff1d(dev, L).astype(np.int32)
        check(len(L) == 25 and len(U) == 27, f'Incorrect budget for {name}')
        check(set(L).isdisjoint(set(U)), 'L y U solapados')
        check(np.array_equal(np.bincount([truth[int(g)] for g in L],minlength=5), quota),
              f'Incorrect quotas in {name}')
        selected[name] = (L, U)
    return selected


def indices_for(groups, acquisition_ids):
    return np.flatnonzero(np.isin(groups, acquisition_ids))


def preprocessing(X, y, L, rest):
    check(len(np.unique(y[L])) == 5, 'A training class is missing')
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        warnings.simplefilter('ignore', UserWarning)
        scores, _ = f_classif(X[L].astype(np.float64), y[L])
    scores = np.nan_to_num(scores, nan=0.0, neginf=0.0,
                           posinf=np.finfo(np.float64).max)
    ranking = np.lexsort((np.arange(X.shape[1]), -np.maximum(scores, 0.0)))
    selected = np.asarray(ranking[:K], dtype=np.int32)
    scaler = StandardScaler().fit(X[L][:, selected].astype(np.float64))
    Xl = scaler.transform(X[L][:, selected].astype(np.float64)).astype(np.float32)
    Xr = scaler.transform(X[rest][:, selected].astype(np.float64)).astype(np.float32)
    check(np.isfinite(Xl).all() and np.isfinite(Xr).all(), 'Non-finite preprocessing output')
    return Xl, Xr, selected


def create_svm(C, seed):
    return SVC(C=float(C),kernel='rbf',gamma='scale',class_weight='balanced',
               probability=True,random_state=int(seed),cache_size=512)


def probs_aligned(model, X):
    raw = model.predict_proba(X)
    p = np.zeros((len(X), 5), dtype=np.float64)
    p[:, np.asarray(model.classes_, dtype=int)] = raw
    check(np.isfinite(p).all(), 'Probabilidades invalidas')
    return p


def fit_classifier(method, config, Xl, yl, Xu, groups_u, seed):
    """No y_U: the function does not access withheld labels."""
    if method == 'svm_rbf':
        clf = create_svm(config['C'], seed)
        clf.fit(Xl, yl)
        return clf, []
    check(method == 'svm_self_training', 'Metodo desconocido')
    Xt, yt = Xl.copy(), yl.copy()
    remaining = np.unique(groups_u)
    accepted = []
    for iteration in range(MAX_PSEUDO_ROUNDS):
        clf = create_svm(config['C'], seed + iteration)
        clf.fit(Xt, yt)
        new_X, new_y, chosen = [], [], []
        for gid in remaining:
            rows = np.flatnonzero(groups_u == gid)
            p = probs_aligned(clf, Xu[rows]).mean(axis=0)
            guessed = int(np.argmax(p))
            if float(p[guessed]) >= float(config['threshold']):
                new_X.append(Xu[rows])
                new_y.append(np.full(len(rows), guessed, dtype=np.int8))
                chosen.append(int(gid))
                accepted.append({'iteration':iteration+1,'acquisition_id':int(gid),
                                 'pseudo_label':guessed,'confidence':float(p[guessed])})
        if not chosen:
            break
        Xt = np.concatenate([Xt]+new_X,axis=0)
        yt = np.concatenate([yt]+new_y,axis=0)
        remaining = np.setdiff1d(remaining,chosen)
        if not len(remaining):
            break
    clf = create_svm(config['C'],seed + 100)
    clf.fit(Xt,yt)
    return clf, accepted


def predict_acquisition(probs, gr, expected):
    predictions = {}
    for gid in expected:
        rows = np.flatnonzero(gr == gid)
        check(len(rows) == 32, f'Acquisition {gid} incompleta')
        predictions[int(gid)] = int(np.argmax(probs[rows].mean(axis=0)))
    return predictions


def metrics(truth, pred):
    return {'macro_f1':float(f1_score(truth,pred,average='macro',labels=[0,1,2,3,4],zero_division=0)),
            'accuracy':float(accuracy_score(truth,pred)),
            'balanced_accuracy':float(balanced_accuracy_score(truth,pred))}


def execute_job(X,y,groups,truth,plan,method,output,sha,config):
    fold, seed, scenario = plan['fold'],plan['seed'],plan['scenario']
    folder = output / f'seed_{seed:03d}' / f'fold_{fold:02d}' / scenario
    file_npz = folder / f'{method}.npz'
    file_json = folder / f'{method}.json'
    signature = {'version':VERSION,'dataset_sha256':sha,'fold':fold,'seed':seed,
                 'scenario':scenario,'method':method,'config':config,
                 'L':plan['labeled_ids'],'U':plan['unlabeled_ids'],
                 'T':plan['test_ids']}
    if file_npz.exists() or file_json.exists():
        check(file_npz.is_file() and file_json.is_file(), f'Checkpoint incompleto: {folder}')
        previous = json.loads(file_json.read_text(encoding='utf-8'))
        check(previous['signature']==signature and previous['npz_sha256']==sha256_file(file_npz),
              f'Checkpoint incompatible: {folder}')
        return False
    Lids = np.asarray(plan['labeled_ids'],dtype=np.int32)
    Uids = np.asarray(plan['unlabeled_ids'],dtype=np.int32)
    Tids = np.asarray(plan['test_ids'],dtype=np.int32)
    check(not(set(Lids)&set(Uids) or set(Lids)&set(Tids) or set(Uids)&set(Tids)),
          'Partition overlap')
    L = indices_for(groups, Lids)
    U = indices_for(groups, Uids)
    T = indices_for(groups, Tids)
    t0 = time.perf_counter()
    Xl, Xrest, selected = preprocessing(X,y,L,np.r_[U,T])
    Xu, Xtest = Xrest[:len(U)],Xrest[len(U):]
    model_seed = int(seed*1000000 + fold*10000 + 21*100 + (0 if method=='svm_rbf' else 1))
    clf,accepted = fit_classifier(method,config,Xl,y[L],Xu,groups[U],model_seed)
    predicted = predict_acquisition(probs_aligned(clf,Xtest),groups[T],Tids)
    truth_test = np.asarray([truth[int(g)] for g in Tids],dtype=np.int8)
    predicted_test = np.asarray([predicted[int(g)] for g in Tids],dtype=np.int8)
    seconds = time.perf_counter()-t0
    
    save_npz(file_npz,ids=Tids,truth=truth_test,pred=predicted_test,
             selected_features=selected)
    
    audit = []
    for event in accepted:
        row = dict(event)
        row['true_label_posthoc'] = truth[event['acquisition_id']]
        row['correct_posthoc'] = int(row['pseudo_label']==row['true_label_posthoc'])
        audit.append(row)
    save_json(file_json,{'signature':signature,'npz_sha256':sha256_file(file_npz),
                         'metrics_test_fold':metrics(truth_test,predicted_test),
                         'duration_seconds':seconds,'accepted_pseudo_labels':audit,
                         'n_pseudo_accepted':len(audit)})
    return True


def consolidate(output, truth):
    by_fold, by_seed, pairs, all_pred, by_pseudo = [],[],[],[],[]
    folds = list(external_splits(np.asarray(sorted(truth)),truth))
    for scenario in SCENARIOS:
        for seed in SEEDS:
            combined={m:{} for m in METHODS}
            for fold, dev, test in folds:
                folder=output/f'seed_{seed:03d}'/f'fold_{fold:02d}'/scenario
                for method in METHODS:
                    jfile=folder/f'{method}.json'
                    pfile=folder/f'{method}.npz'
                    if not(jfile.is_file() and pfile.is_file()):
                        continue
                    data=json.loads(jfile.read_text(encoding='utf-8'))
                    check(data['npz_sha256']==sha256_file(pfile),'Hash checkpoint invalido')
                    with np.load(pfile,allow_pickle=False) as z:
                        gids,tr,pr = z['ids'],z['truth'],z['pred']
                    check(len(gids)==13 and set(map(int,gids))==set(map(int,test)),
                          'Test data do not match external fold')
                    for g,t,p in zip(gids,tr,pr):
                        g=int(g)
                        check(g not in combined[method],'OOF repetido')
                        check(truth[g]==int(t),'Etiqueta OOF incoherente')
                        combined[method][g]=(int(t),int(p))
                        all_pred.append({'scenario':scenario,'seed':seed,'fold':fold,
                                         'method':method,'acquisition_id':g,
                                         'true_label':int(t),'predicted_label':int(p)})
                    by_fold.append({'scenario':scenario,'seed':seed,'fold':fold,
                                    'method':method,**data['metrics_test_fold'],
                                    'seconds':data['duration_seconds']})
                    for ev in data['accepted_pseudo_labels']:
                        by_pseudo.append({'scenario':scenario,'seed':seed,'fold':fold,
                                          'method':method,**ev})
            for method in METHODS:
                if len(combined[method])==65:
                    g=sorted(combined[method])
                    met=metrics([combined[method][i][0] for i in g],
                                [combined[method][i][1] for i in g])
                    by_seed.append({'scenario':scenario,'seed':seed,'method':method,**met})
            if all(len(combined[m])==65 for m in METHODS):
                scores={m:metrics([combined[m][i][0] for i in sorted(combined[m])],
                                  [combined[m][i][1] for i in sorted(combined[m])])['macro_f1']
                        for m in METHODS}
                p_svm=np.array([combined['svm_rbf'][i][1] for i in sorted(combined['svm_rbf'])])
                p_ssl=np.array([combined['svm_self_training'][i][1] for i in sorted(combined['svm_self_training'])])
                pairs.append({'scenario':scenario,'seed':seed,
                              'svm_macro_f1':scores['svm_rbf'],
                              'ssl_macro_f1':scores['svm_self_training'],
                              'delta_macro_f1_ssl_minus_svm':scores['svm_self_training']-scores['svm_rbf'],
                              'n_acquisition_predictions_changed':int(np.sum(p_svm!=p_ssl))})
    save_csv(output/'21_resultados_por_fold.csv',by_fold)
    save_csv(output/'21_resultados_oof_por_semilla.csv',by_seed)
    save_csv(output/'21_diferencias_pareadas.csv',pairs)
    save_csv(output/'21_predicciones_oof.csv',all_pred)
    save_csv(output/'21_auditoria_pseudoetiquetas.csv',by_pseudo)
    summary=[]
    for scenario,quota in SCENARIOS.items():
        for method in METHODS:
            rows=[r for r in by_seed if r['scenario']==scenario and r['method']==method]
            values=np.array([r['macro_f1'] for r in rows],dtype=float)
            elapsed=[r['seconds'] for r in by_fold if r['scenario']==scenario and r['method']==method]
            pseudo=[r for r in by_pseudo if r['scenario']==scenario and r['method']==method]
            summary.append({'scenario':scenario,'healthy_labels':quota[0],
                            'fault_labels_per_class':quota[1],
                            'total_labeled':25,'method':method,'n_complete_seeds':len(rows),
                            'macro_f1_mean':float(np.mean(values)) if len(values) else '',
                            'macro_f1_sample_sd':float(np.std(values,ddof=1)) if len(values)>1 else '',
                            'mean_seconds_per_fold_run':float(np.mean(elapsed)) if elapsed else '',
                            'n_pseudo_events':len(pseudo),
                            'pseudo_correct_events':sum(int(e['correct_posthoc']) for e in pseudo)})
    save_csv(output/'21_tabla_principal.csv',summary)
    comparisons=[]
    for scenario in SCENARIOS:
        vals=np.array([r['delta_macro_f1_ssl_minus_svm'] for r in pairs if r['scenario']==scenario])
        comparisons.append({'scenario':scenario,'n_complete_seeds':len(vals),
                            'delta_mean':float(np.mean(vals)) if len(vals) else '',
                            'delta_sd':float(np.std(vals,ddof=1)) if len(vals)>1 else '',
                            'positive_seeds':int(np.sum(vals>1e-12)),
                            'ties':int(np.sum(np.abs(vals)<=1e-12)),
                            'negative_seeds':int(np.sum(vals< -1e-12))})
    save_csv(output/'21_resumen_pareado.csv',comparisons)
    if any(r['n_complete_seeds'] for r in summary):
        try:
            import matplotlib
            matplotlib.use('Agg')
            import matplotlib.pyplot as plt
            fig,ax=plt.subplots(figsize=(8.2,5.3))
            for method in METHODS:
                dat=[r for r in summary if r['method']==method]
                xx=[r['fault_labels_per_class'] for r in dat if r['n_complete_seeds']]
                yy=[r['macro_f1_mean'] for r in dat if r['n_complete_seeds']]
                ee=[r['macro_f1_sample_sd'] if r['macro_f1_sample_sd']!='' else 0
                    for r in dat if r['n_complete_seeds']]
                if xx: ax.errorbar(xx,yy,yerr=ee,marker='o',capsize=4,label=method)
            ax.set(xticks=[1,2,3],xlabel='Labeled fault acquisitions per class (total labels = 25)',
                   ylabel='Acquisition-level OOF macro-F1')
            ax.legend();ax.grid(alpha=0.2);fig.tight_layout()
            fig.savefig(output/'21_curva_composicion_etiquetas.png',dpi=250,bbox_inches='tight')
            fig.savefig(output/'21_curva_composicion_etiquetas.pdf',bbox_inches='tight')
            plt.close(fig)
        except ImportError:
            print('Matplotlib unavailable: CSV files saved without plots')
    return len(by_fold),len(by_seed),len(pairs)


def main():
    parser=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--source',type=Path,default=SOURCE,help='Path to Welch NPZ file')
    parser.add_argument('--output',type=Path,default=None,help='Output directory')
    parser.add_argument('--audit-only',action='store_true',help='Audit dataset and partitions only')
    parser.add_argument('--max-jobs',type=int,default=0,help='Number of new training runs (0=all)')
    parser.add_argument('--sensitivity',action='store_true',help='Fixed secondary configuration C=10, tau=0.95; independent output directory')
    args=parser.parse_args()
    check(args.max_jobs>=0,'--max-jobs must be nonnegative')
    config_svm={'C':10.0 if args.sensitivity else 1.0}
    config_ssl={'C':10.0 if args.sensitivity else 1.0,
                'threshold':0.95 if args.sensitivity else 0.85}
    output=args.output or (Path(str(OUT)+'_sensibilidad_C10_T095') if args.sensitivity else OUT)
    print('='*85)
    print('EXPERIMENT 21 - LABEL ALLOCATION (FIXED TOTAL = 25)')
    print('Version:',VERSION,'scikit-learn:',sklearn.__version__)
    print('Dataset:',args.source)
    print('Output:',output)
    print('Configuraciones FIJAS:',config_svm,config_ssl)
    print('No internal CV: only one labeled fault acquisition per class in scenario A')
    X,y,groups,ids,truth=load_dataset(args.source)
    sha=sha256_file(args.source)
    print('Shape:',X.shape,'acquisitions:',len(ids),'SHA256:',sha)
    plans=[]
    folds=list(external_splits(ids,truth))
    for seed in SEEDS:
        for fold,dev,test in folds:
            selections=select_scenarios(dev,truth,seed,fold)
            for scenario,(L,U) in selections.items():
                check(set(L)|set(U)==set(dev),'Development set is not fully covered')
                check(not(set(L)&set(test) or set(U)&set(test)), 'Test contaminado')
                plans.append({'seed':seed,'fold':fold,'scenario':scenario,
                              'labeled_ids':[int(v) for v in L],
                              'unlabeled_ids':[int(v) for v in U],
                              'test_ids':[int(v) for v in test]})
    check(len(plans)==75,'Plan does not contain 75 configurations')
    manifest={'version':VERSION,'sha256':sha,'source':str(args.source),
              'python':platform.python_version(),'sklearn':sklearn.__version__,
              'config_svm':config_svm,'config_ssl':config_ssl,
              'preprocessing':'ANOVA 1024 + scaler trained on L only',
              'seeds':list(SEEDS),'outer_seed':OUTER_SPLIT_SEED,
              'scenarios':{k:list(v) for k,v in SCENARIOS.items()},'plan':plans,
              'design_note':'No internal CV: impossible to train all 5 classes in every inner fold when one fault acquisition per class is labeled. Fixed hyperparameters for fair scenarios.'}
    output.mkdir(parents=True,exist_ok=True)
    manifest_path=output/'21_manifiesto_experimento.json'
    if manifest_path.exists():
        old=json.loads(manifest_path.read_text(encoding='utf-8'))
        check(all(old.get(key)==manifest[key] for key in ('version','sha256','config_svm','config_ssl','plan')),
              'Incompatible manifest; use another --output directory')
    else:
        save_json(manifest_path,manifest)
    print('Escenarios:',SCENARIOS)
    print('Plan:',len(plans),'configuraciones; trabajos:',len(plans)*len(METHODS))
    if args.audit_only:
        print('AUDIT OK - NO CLASSIFIERS WERE TRAINED.')
        return
    new_count=0
    for plan in plans:
        for method in METHODS:
            config=config_svm if method=='svm_rbf' else config_ssl
            is_new=execute_job(X,y,groups,truth,plan,method,output,sha,config)
            if is_new:
                new_count+=1
                print(f"[{new_count}] seed {plan['seed']} fold {plan['fold']} {plan['scenario']} {method} COMPLETADO",flush=True)
            if args.max_jobs and new_count >= args.max_jobs:
                print('Partial results saved (fold, OOF seeds, pairs):',consolidate(output,truth))
                return
    print('FINALIZADO. (fold, OOF seeds, pares):',consolidate(output,truth))
    print('Results:',output)


if __name__=='__main__':
    main()
