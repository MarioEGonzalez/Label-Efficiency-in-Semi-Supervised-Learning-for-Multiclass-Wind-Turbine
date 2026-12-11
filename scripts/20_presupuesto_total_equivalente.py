"""Compare matched total annotation budgets of 25, 29, and 33."""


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
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, confusion_matrix
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

ROOT = Path(__file__).resolve().parents[1]


SOURCE_CANDIDATES = (
    ROOT / "03_representaciones" / "01_welch_psd" / "03_welch_psd_2080.npz",
    ROOT
    / "03_representaciones" / "01_welch_psd" / "03_welch_psd_2080.npz",
)
SOURCE = next((p for p in SOURCE_CANDIDATES if p.is_file()), SOURCE_CANDIDATES[0])
OUT = ROOT / "20_presupuesto_total_equivalente"
SEEDS = (11, 22, 33, 44, 55)
BUDGETS = (25, 29, 33)



QUOTAS = {25: (17, 2, 2, 2, 2),
          29: (17, 3, 3, 3, 3),
          33: (21, 3, 3, 3, 3)}
K = 1024
OUTER_SPLIT_SEED = 20261109
SVM_CANDIDATES = ({"C": 1.0}, {"C": 10.0})
SSL_CANDIDATES = ({"C": 1.0, "threshold": 0.85},
                  {"C": 10.0, "threshold": 0.95})
MAX_PSEUDO_ROUNDS = 4
VERSION = '20_equal_total_nested_grouped_v1_20261208_source_autodetect'


def check(condition, message):
    if not bool(condition):
        raise RuntimeError(message)


def file_sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + '.tmp')
    temp.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False), encoding='utf-8')
    os.replace(temp, path)


def write_csv(path, rows):
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + '.tmp')
    with open(temp, 'w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temp, path)


def write_npz(path, **kwargs):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + '.tmp')
    with open(temp, 'wb') as f:
        np.savez_compressed(f, **kwargs)
    os.replace(temp, path)


def read_data(source):
    check(source.is_file(), f'The following file does not exist: dataset original Welch: {source}')
    with np.load(source, allow_pickle=False) as data:
        needed = {'X_welch', 'y_windows', 'group_ids', 'window_id'}
        check(needed.issubset(set(data.files)), f'Claves faltantes: {needed - set(data.files)}')
        X = np.asarray(data['X_welch'], dtype=np.float32)
        y = np.asarray(data['y_windows'], dtype=np.int8)
        groups = np.asarray(data['group_ids'], dtype=np.int32)
        window_id = np.asarray(data['window_id'])
    check(X.shape == (2080, 6168), f'Matriz Welch inesperada: {X.shape}')
    check(y.shape == groups.shape == window_id.shape == (2080,), 'Metadatos inconsistentes')
    check(np.array_equal(window_id, np.arange(2080)), 'window_id does not match 0..2079')
    check(np.isfinite(X).all(), 'X contiene NaN/Inf')
    ids = np.unique(groups)
    check(len(ids) == 65, 'Expected 65 acquisitions')
    lookup = {}
    for gid in ids:
        mask = groups == gid
        check(int(mask.sum()) == 32, f'Group {gid} does not contain 32 windows')
        vals = np.unique(y[mask])
        check(len(vals) == 1, f'Inconsistent labels in group {gid}')
        lookup[int(gid)] = int(vals[0])
    counts = np.bincount([lookup[int(i)] for i in ids], minlength=5)
    check(np.array_equal(counts, [45,5,5,5,5]), f'Unexpected class counts: {counts}')
    return X, y, groups, ids, lookup


def outer_folds(ids, lookup):
    labels = np.array([lookup[int(i)] for i in ids])
    splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=OUTER_SPLIT_SEED)
    for fold, (develop_pos, test_pos) in enumerate(splitter.split(ids, labels), 1):
        development, test = np.sort(ids[develop_pos]), np.sort(ids[test_pos])
        check(len(development)==52 and len(test)==13, 'Incorrect fold size')
        expected_dev = [36,4,4,4,4]
        expected_test = [9,1,1,1,1]
        check(np.array_equal(np.bincount([lookup[int(v)] for v in development], minlength=5),expected_dev), 'Development classes')
        check(np.array_equal(np.bincount([lookup[int(v)] for v in test], minlength=5),expected_test), 'Test classes')
        yield fold, development, test


def nested_labeled(development, lookup, seed, fold):
    rng = np.random.default_rng(seed * 100000 + fold)
    pools = {c: rng.permutation([int(g) for g in development if lookup[int(g)] == c]) for c in range(5)}
    result = {}
    for budget in BUDGETS:
        quota = QUOTAS[budget]
        labeled = np.sort(np.concatenate([pools[c][:quota[c]] for c in range(5)])).astype(np.int32)
        unlabeled = np.setdiff1d(development, labeled).astype(np.int32)
        check(len(labeled)==budget and len(unlabeled)==52-budget, 'Presupuesto mal construido')
        check(set(labeled).isdisjoint(set(unlabeled)), 'L and U overlap')
        result[budget] = (labeled, unlabeled)
    check(set(result[25][0]) < set(result[29][0]) < set(result[33][0]), 'Budgets are not nested')
    return result


def indices_for(groups, acquisition_ids):
    return np.flatnonzero(np.isin(groups, acquisition_ids))


def fit_transform_preprocessing(X, y, labeled_idx, other_idx):
    """Fit ANOVA and the scaler only on the current labeled training windows."""
    check(len(np.unique(y[labeled_idx])) == 5, 'Missing classes in internal training')
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        warnings.simplefilter('ignore', UserWarning)
        scores, _ = f_classif(X[labeled_idx].astype(np.float64), y[labeled_idx])
    scores = np.nan_to_num(scores, nan=0.0, neginf=0.0, posinf=np.finfo(np.float64).max)
    ranking = np.lexsort((np.arange(X.shape[1]), -np.maximum(scores, 0)))
    selected = np.asarray(ranking[:K], dtype=np.int32)
    scaler = StandardScaler().fit(X[labeled_idx][:, selected].astype(np.float64))
    x_l = scaler.transform(X[labeled_idx][:, selected].astype(np.float64)).astype(np.float32)
    x_o = scaler.transform(X[other_idx][:, selected].astype(np.float64)).astype(np.float32)
    check(np.isfinite(x_l).all() and np.isfinite(x_o).all(), 'Non-finite preprocessing output')
    return x_l, x_o, selected


def svm_model(C, seed):
    return SVC(C=float(C), kernel='rbf', gamma='scale', class_weight='balanced',
               probability=True, random_state=int(seed), cache_size=512)


def predict_aligned(model, X):
    proba_raw = model.predict_proba(X)
    proba = np.zeros((len(X), 5), dtype=np.float64)
    proba[:, np.asarray(model.classes_, dtype=int)] = proba_raw
    check(np.isfinite(proba).all(), 'Invalid probabilities')
    return proba


def fit_predictor(method, config, X_l, y_l, groups_l, X_u, groups_u, seed):
    """X_u contains only unlabeled development acquisitions.

    Note: ground-truth labels for U are not passed to this function.
    """
    if method == 'svm_rbf':
        model = svm_model(config['C'], seed)
        model.fit(X_l, y_l)
        return model, {'accepted_by_iteration': [], 'n_accepted_groups': 0}
    check(method == 'svm_self_training', f'Unknown method: {method}')
    threshold = float(config['threshold'])
    train_X = X_l.copy()
    train_y = y_l.copy()
    remaining = np.unique(groups_u)
    accepted_total = 0
    round_info = []
    for iteration in range(MAX_PSEUDO_ROUNDS):
        model = svm_model(config['C'], seed + iteration)
        model.fit(train_X, train_y)
        additional_x = []
        additional_y = []
        accepted_ids = []
        for gid in remaining:
            rows = np.flatnonzero(groups_u == gid)
            p = predict_aligned(model, X_u[rows]).mean(axis=0)
            pseudo = int(np.argmax(p))
            if float(p[pseudo]) >= threshold:
                additional_x.append(X_u[rows])
                additional_y.append(np.full(len(rows), pseudo, dtype=np.int8))
                accepted_ids.append(int(gid))
        round_info.append({'iteration':iteration+1, 'accepted_acquisitions':len(accepted_ids)})
        if not accepted_ids:
            break
        train_X = np.concatenate([train_X] + additional_x, axis=0)
        train_y = np.concatenate([train_y] + additional_y)
        remaining = np.setdiff1d(remaining, accepted_ids)
        accepted_total += len(accepted_ids)
        if len(remaining) == 0:
            break
    model = svm_model(config['C'], seed + 100)
    model.fit(train_X, train_y)
    return model, {'accepted_by_iteration': round_info, 'n_accepted_groups':accepted_total}


def acquisition_predictions(probabilities, group_ids, expected_ids):
    pred = {}
    for gid in expected_ids:
        rows = np.flatnonzero(group_ids == gid)
        check(len(rows) == 32, f'Prediction has incomplete windows: {gid}')
        pred[int(gid)] = int(np.argmax(probabilities[rows].mean(axis=0)))
    return pred


def metric(truth, pred):
    return {'macro_f1':float(f1_score(truth,pred,average='macro',labels=[0,1,2,3,4],zero_division=0)),
            'accuracy':float(accuracy_score(truth,pred)),
            'balanced_accuracy':float(balanced_accuracy_score(truth,pred))}


def evaluate_candidate(X, y, groups, lookup, labeled_ids, unlabeled_ids, method, config, seed, fold, budget, candidate_number):
    labels = np.array([lookup[int(g)] for g in labeled_ids])
    
    
    n_folds = min(int(np.bincount(labels, minlength=5)[1:].min()), 3)
    check(n_folds >= 2, 'Insufficient labeled fault acquisitions for internal CV')
    splitter = StratifiedKFold(n_splits=n_folds, shuffle=True,
                              random_state=seed * 10000 + fold * 100 + budget)
    val_all, pred_all, fold_details = [], [], []
    for j, (trainpos, valpos) in enumerate(splitter.split(labeled_ids, labels), 1):
        inner_l = labeled_ids[trainpos]
        inner_v = labeled_ids[valpos]
        check(set(inner_l).isdisjoint(inner_v), 'Fuga L/V interna')
        check(set(unlabeled_ids).isdisjoint(set(inner_v)), 'Validation data included in the unlabeled pool')
        
        
        train_idx = indices_for(groups, inner_l)
        u_idx = indices_for(groups, unlabeled_ids)
        val_idx = indices_for(groups, inner_v)
        other_idx = np.r_[u_idx, val_idx]
        Xt, Xothers, _ = fit_transform_preprocessing(X,y,train_idx,other_idx)
        Xu = Xothers[:len(u_idx)]
        Xv = Xothers[len(u_idx):]
        random_seed = int(seed * 1000000 + fold * 10000 + budget * 100 + j * 10 + candidate_number)
        classifier, notes = fit_predictor(method,config,Xt,y[train_idx],groups[train_idx],Xu,groups[u_idx],random_seed)
        pred = acquisition_predictions(predict_aligned(classifier,Xv), groups[val_idx],inner_v)
        for gid in inner_v:
            val_all.append(lookup[int(gid)])
            pred_all.append(pred[int(gid)])
        fold_details.append({'inner_fold':j, 'n_labeled_fit':len(inner_l),
                             'n_inner_validation':len(inner_v), **notes})
    
    return metric(np.array(val_all), np.array(pred_all)), fold_details


def final_prediction(X,y,groups,lookup,labeled_ids,unlabeled_ids,test_ids,method,config,seed,fold,budget):
    L = indices_for(groups,labeled_ids)
    U = indices_for(groups,unlabeled_ids)
    T = indices_for(groups,test_ids)
    Xt, Xrest, selected = fit_transform_preprocessing(X,y,L,np.r_[U,T])
    Xu, Xtest = Xrest[:len(U)], Xrest[len(U):]
    model_seed = int(seed * 1000000 + fold * 10000 + budget * 100 + 999)
    model, notes = fit_predictor(method,config,Xt,y[L],groups[L],Xu,groups[U],model_seed)
    pred = acquisition_predictions(predict_aligned(model,Xtest),groups[T],test_ids)
    truth = np.array([lookup[int(g)] for g in test_ids],dtype=np.int8)
    estimates = np.array([pred[int(g)] for g in test_ids],dtype=np.int8)
    return truth,estimates,notes,selected


def run_job(X,y,groups,lookup, fold,develop_ids,test_ids,seed,budget,labeled_ids,unlabeled_ids,method,out_folder,source_sha):
    path = out_folder / f'{method}.npz'
    meta = out_folder / f'{method}.json'
    signature = {'version':VERSION,'source_sha256':source_sha,'fold':fold,'seed':seed,
                 'total_labels':budget,'method':method,
                 'labeled_ids':list(map(int,labeled_ids)),
                 'unlabeled_ids':list(map(int,unlabeled_ids)),
                 'test_ids':list(map(int,test_ids))}
    if path.exists() or meta.exists():
        check(path.exists() and meta.exists(), f'Partial checkpoint: {path}')
        info = json.loads(meta.read_text(encoding='utf-8'))
        check(info['signature']==signature and info['npz_sha256']==file_sha256(path),
              f'Checkpoint incompatible: {path}')
        return False
    configs = SVM_CANDIDATES if method=='svm_rbf' else SSL_CANDIDATES
    evaluations=[]
    t0 = time.perf_counter()
    for ci, config in enumerate(configs):
        val_metrics,details = evaluate_candidate(X,y,groups,lookup,labeled_ids,unlabeled_ids,method,config,
                                                 seed,fold,budget,ci)
        evaluations.append({'candidate_index':ci,'config':config,'cv':val_metrics,'folds':details})
    chosen = max(evaluations,key=lambda row:(row['cv']['macro_f1'],row['cv']['accuracy'],-row['candidate_index']))
    truth,pred,notes,selected = final_prediction(X,y,groups,lookup,labeled_ids,unlabeled_ids,test_ids,
                                                 method,chosen['config'],seed,fold,budget)
    elapsed = time.perf_counter()-t0
    write_npz(path,ids=np.asarray(test_ids),truth=truth,pred=pred,selected_features=selected)
    write_json(meta,{'signature':signature,'npz_sha256':file_sha256(path),'candidates':evaluations,
                     'selected_candidate':chosen['candidate_index'],'selected_config':chosen['config'],
                     'test_metrics':metric(truth,pred),'elapsed_seconds':elapsed,'pseudo_labels':notes,
                     'n_inner_folds':2 if budget==25 else 3})
    return True


def compile_outputs(out_folder, lookup):
    folds, seeds, budgets, methods = list(outer_folds(np.array(sorted(lookup)),lookup)),SEEDS,BUDGETS,('svm_rbf','svm_self_training')
    by_fold,by_seed,pairs,all_predictions=[] , [], [], []
    for budget in budgets:
        for seed in seeds:
            predictions={m:{} for m in methods}
            for fold, develop, test in folds:
                folder=out_folder/f'seed_{seed:03d}'/f'fold_{fold:02d}'/f'B_{budget:02d}'
                for method in methods:
                    p=folder/f'{method}.npz'
                    j=folder/f'{method}.json'
                    if not(p.is_file() and j.is_file()):
                        continue
                    with np.load(p,allow_pickle=False) as archive:
                        ids=archive['ids'];tr=archive['truth'];yp=archive['pred']
                    for g,t,pr in zip(ids,tr,yp):
                        gid=int(g)
                        check(gid not in predictions[method],f'Duplicate OOF prediction: {gid}')
                        check(lookup[gid]==int(t),'Etiqueta OOF incompatible')
                        predictions[method][gid]=(int(t),int(pr))
                        all_predictions.append({'budget_total':budget,'seed':seed,'fold':fold,'method':method,
                                                'acquisition_id':gid,'truth':int(t),'pred':int(pr)})
                    info=json.loads(j.read_text(encoding='utf-8'))
                    by_fold.append({'budget_total':budget,'seed':seed,'fold':fold,'method':method,
                                    'macro_f1':info['test_metrics']['macro_f1'],
                                    'accuracy':info['test_metrics']['accuracy'],
                                    'seconds':info['elapsed_seconds'],
                                    'selected_config':json.dumps(info['selected_config'])})
            for method in methods:
                data=predictions[method]
                if len(data)==65:
                    yy=np.array([data[g][0] for g in sorted(data)])
                    pp=np.array([data[g][1] for g in sorted(data)])
                    met=metric(yy,pp)
                    by_seed.append({'budget_total':budget,'seed':seed,'method':method,**met})
            if all(len(predictions[m])==65 for m in methods):
                a=next(q for q in by_seed if q['budget_total']==budget and q['seed']==seed and q['method']=='svm_rbf')
                b=next(q for q in by_seed if q['budget_total']==budget and q['seed']==seed and q['method']=='svm_self_training')
                pairs.append({'budget_total':budget,'seed':seed,
                              'delta_macro_f1_ssl_minus_svm':b['macro_f1']-a['macro_f1']})
    write_csv(out_folder/'20_resultados_fold.csv',by_fold)
    write_csv(out_folder/'20_predicciones_oof.csv',all_predictions)
    write_csv(out_folder/'20_resultados_por_semilla.csv',by_seed)
    write_csv(out_folder/'20_diferencias_pareadas.csv',pairs)
    summaries=[]
    for budget in budgets:
        for method in methods:
            rows=[r for r in by_seed if r['budget_total']==budget and r['method']==method]
            if rows:
                v=np.array([r['macro_f1'] for r in rows],dtype=float)
                summaries.append({'budget_total':budget,'method':method,'n_seeds_completed':len(rows),
                                  'macro_f1_mean':float(v.mean()),
                                  'macro_f1_sample_sd':float(v.std(ddof=1)) if len(v)>1 else None})
    write_csv(out_folder/'20_tabla_principal.csv',summaries)
    if summaries:
        try:
            import matplotlib
            matplotlib.use('Agg')
            import matplotlib.pyplot as plt
            fig,ax=plt.subplots(figsize=(8,5))
            for method in methods:
                data=sorted([r for r in summaries if r['method']==method],key=lambda r:r['budget_total'])
                if len(data)>0:
                    ax.errorbar([r['budget_total'] for r in data],[r['macro_f1_mean'] for r in data],
                                yerr=[r['macro_f1_sample_sd'] or 0 for r in data],
                                marker='o',capsize=4,label=method)
            ax.set(xlabel='Total labeled acquisitions (including internal model selection)',
                   ylabel='Acquisition-level pooled OOF macro-F1',xticks=list(BUDGETS))
            ax.legend();ax.grid(alpha=.2);fig.tight_layout()
            fig.savefig(out_folder/'20_curva_presupuesto_total.pdf',bbox_inches='tight')
            fig.savefig(out_folder/'20_curva_presupuesto_total.png',dpi=250,bbox_inches='tight')
            plt.close(fig)
        except ImportError:
            print('Matplotlib unavailable: CSV files saved; no figure generated.')
    return len(by_fold),len(by_seed),len(pairs)


def main():
    parser=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--source',type=Path,default=SOURCE,help='Path to Welch NPZ file')
    parser.add_argument('--output',type=Path,default=OUT,help='Output directory')
    parser.add_argument('--audit-only',action='store_true',help='Validate dataset and partitions without training')
    parser.add_argument('--max-jobs',type=int,default=0,help='Maximum number of new jobs (0=all)')
    args=parser.parse_args()
    check(args.max_jobs>=0,'max-jobs must be >= 0')
    start=time.perf_counter()
    print('='*85)
    print('EXPERIMENT 20 - MATCHED TOTAL ANNOTATION BUDGETS / GROUPED INTERNAL VALIDATION')
    print('Version:',VERSION,'scikit-learn:',sklearn.__version__)
    print('Source:',args.source)
    print('Destino:',args.output)
    X,y,groups,ids,lookup=read_data(args.source)
    sha=file_sha256(args.source)
    print('Dataset:',X.shape,'Grupos:',len(ids),'SHA256:',sha)
    folds=list(outer_folds(ids,lookup))
    plans=[]
    for seed in SEEDS:
        for fold,dev,test in folds:
            selections=nested_labeled(dev,lookup,seed,fold)
            for budget,(L,U) in selections.items():
                check(not(set(L)&set(test) or set(U)&set(test) or set(L)&set(U)), 'Fuga de grupos')
                check(set(L)|set(U)==set(dev),'Development acquisitions are not fully covered')
                plans.append({'seed':seed,'fold':fold,'budget_total':budget,
                              'development_ids':list(map(int,dev)),
                              'labeled_ids':list(map(int,L)),
                              'unlabeled_ids':list(map(int,U)),
                              'test_ids':list(map(int,test))})
    args.output.mkdir(parents=True,exist_ok=True)
    manifest={'version':VERSION,'source':str(args.source),'sha256':sha,
              'python':platform.python_version(),'sklearn':sklearn.__version__,
              'seeds':list(SEEDS),'budgets':list(BUDGETS),'quotas':{str(k):list(v) for k,v in QUOTAS.items()},
              'outer_seed':OUTER_SPLIT_SEED,'plan':plans}
    manifest_path=args.output/'20_manifiesto_experimento.json'
    if manifest_path.exists():
        old=json.loads(manifest_path.read_text(encoding='utf-8'))
        check(old['version']==VERSION and old['sha256']==sha and old['plan']==plans,
              'Existing manifest is incompatible; use a new output directory')
    else:
        write_json(manifest_path,manifest)
    print('Protocolo auditado:',len(plans),'fold-seed-budget configuraciones')
    print('Planned jobs:',len(plans)*2,'(2 methods per configuration)')
    print('B25: 17 healthy + 2/fault, B29: 17 healthy + 3/fault, B33: 21 healthy + 3/fault')
    print('Internal CV: B25=2 folds; B29/B33=3 folds; ANOVA and scaling fitted within each internal training split')
    if args.audit_only:
        print('AUDIT OK - NO CLASSIFIERS WERE TRAINED.')
        return
    new_count=0
    for p in plans:
        seed,fold,budget=p['seed'],p['fold'],p['budget_total']
        folder=args.output/f'seed_{seed:03d}'/f'fold_{fold:02d}'/f'B_{budget:02d}'
        for method in ('svm_rbf','svm_self_training'):
            generated=run_job(X,y,groups,lookup,fold,np.array(p['development_ids']),np.array(p['test_ids']),
                              seed,budget,np.array(p['labeled_ids']),np.array(p['unlabeled_ids']),
                              method,folder,sha)
            if generated:
                new_count+=1
                print(f'[{new_count}] fold {fold} seed {seed} B={budget} {method} COMPLETADO',flush=True)
            if args.max_jobs and new_count>=args.max_jobs:
                numbers=compile_outputs(args.output,lookup)
                print('Partial results saved. Rows (fold, seed, paired):',numbers)
                return
    numbers=compile_outputs(args.output,lookup)
    print('FINALIZADO. Filas (fold,seed,pareadas):',numbers)
    print('Tiempo total (s):',round(time.perf_counter()-start,1))
    print('Results:',args.output)


if __name__=='__main__':
    main()
