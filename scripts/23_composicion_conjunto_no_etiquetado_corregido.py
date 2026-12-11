"""Evaluate sensitivity to unlabeled-pool composition."""


import argparse
import csv
import hashlib
import json
import os
import platform
import shutil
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
CANDIDATES = (
    ROOT / '03_representaciones' / '01_welch_psd' / '03_welch_psd_2080.npz',
    ROOT / '03_representaciones' / '01_welch_psd' / '03_welch_psd_2080.npz',
)
SOURCE = next((p for p in CANDIDATES if p.is_file()), CANDIDATES[0])
OUT = ROOT / '23_composicion_conjunto_no_etiquetado_svm_seed21_corregido'
OLD_OUT = ROOT / '23_composicion_conjunto_no_etiquetado'
REF21 = ROOT / '21_sensibilidad_etiquetas_sanas_fallas' / '21_predicciones_oof.csv'
SEEDS = (11, 22, 33, 44, 55)
OUTER_SEED = 20261109
METHODS = ('svm_rbf','svm_self_training')
SCENARIOS = ('H19_solo_sanas','MIX19_proporcion_aprox_real','F19_mas_fallas','FULL27_pool_completo')
VERSION = '23_unlabeled_class_composition_svm_seed21_v2_20261208'
OLD_VERSION = '23_unlabeled_class_composition_fixedL_equalU_v1_20261208'
K = 1024
MAX_ROUNDS = 4
C = 1.0
TAU = 0.85


def check(cond, message):
    if not bool(cond):
        raise RuntimeError(message)


def file_sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for buf in iter(lambda:f.read(4*1024*1024),b''):
            h.update(buf)
    return h.hexdigest()


def write_json(path, value):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+'.tmp')
    tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    os.replace(tmp,path)


def write_npz(path,**values):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+'.tmp')
    with open(tmp,'wb') as f:
        np.savez_compressed(f,**values)
    os.replace(tmp,path)


def write_csv(path, rows):
    if not rows: return
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+'.tmp')
    with open(tmp,'w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    os.replace(tmp,path)


def load_dataset(path):
    check(path.is_file(),f'Dataset no encontrado: {path}')
    with np.load(path,allow_pickle=False) as z:
        expected={'X_welch','y_windows','group_ids','window_id'}
        check(expected.issubset(z.files),f'Missing keys {expected-set(z.files)}')
        X=np.asarray(z['X_welch'],dtype=np.float32)
        y=np.asarray(z['y_windows'],dtype=np.int8)
        groups=np.asarray(z['group_ids'],dtype=np.int32)
        wid=np.asarray(z['window_id'])
    check(X.shape==(2080,6168),f'Shape inesperada {X.shape}')
    check(y.shape==groups.shape==wid.shape==(2080,), 'Metadatos incompatibles')
    check(np.array_equal(wid,np.arange(2080)), 'window_id no secuencial')
    check(np.isfinite(X).all(),'X contiene Inf/NaN')
    ids=np.unique(groups)
    check(len(ids)==65,'Expected 65 acquisitions')
    truth={}
    for g in ids:
        iy=np.flatnonzero(groups==g)
        check(len(iy)==32, f'Acquisition {g}: incorrect window count')
        labels=np.unique(y[iy]);check(len(labels)==1,f'Acquisition {g}: inconsistent labels')
        truth[int(g)]=int(labels[0])
    check(np.array_equal(np.bincount(list(truth.values()),minlength=5),[45,5,5,5,5]),'Incompatible class distribution')
    return X,y,groups,ids,truth


def outer_splits(ids,truth):
    yy=np.asarray([truth[int(g)] for g in ids])
    cv=StratifiedKFold(n_splits=5,shuffle=True,random_state=OUTER_SEED)
    for fold,(idev,itest) in enumerate(cv.split(ids,yy),1):
        dev=np.sort(ids[idev]).astype(int);test=np.sort(ids[itest]).astype(int)
        check(np.array_equal(np.bincount([truth[g] for g in dev],minlength=5),[36,4,4,4,4]),'Incorrect development split')
        check(np.array_equal(np.bincount([truth[g] for g in test],minlength=5),[9,1,1,1,1]),'Incorrect test split')
        yield fold,dev,test


def plans_for(dev,test,truth,seed,fold):
    
    rng=np.random.default_rng(seed*100000+fold)
    pools={c:rng.permutation([int(g) for g in dev if truth[int(g)]==c]) for c in range(5)}
    labeled_quota=(17,2,2,2,2)
    labeled=np.sort(np.concatenate([pools[c][:labeled_quota[c]] for c in range(5)])).astype(int)
    remain={c:np.asarray(pools[c][labeled_quota[c]:],dtype=int) for c in range(5)}
    full=np.sort(np.concatenate(list(remain.values()))).astype(int)
    check(len(labeled)==25 and len(full)==27,'Distribucion base de 25/27 no valida')
    check(np.array_equal(np.bincount([truth[g] for g in labeled],minlength=5),[17,2,2,2,2]),'Incorrect labeled subset')
    
    
    rotate=(SEEDS.index(seed)+fold-1)%4
    faults=[1,2,3,4]
    two={faults[rotate],faults[(rotate+1)%4]}
    mixed_fault=[2 if c in two else 1 for c in faults]
    quotas={
        'H19_solo_sanas':(19,0,0,0,0),
        'MIX19_proporcion_aprox_real':(13,*mixed_fault),
        'F19_mas_fallas':(11,2,2,2,2),
        'FULL27_pool_completo':(19,2,2,2,2),
    }
    plans=[]
    for scenario in SCENARIOS:
        quota=quotas[scenario]
        U=np.sort(np.concatenate([remain[c][:quota[c]] for c in range(5)])).astype(int)
        check(len(U)==(27 if scenario.startswith('FULL') else 19),'Cantidad U incorrecta')
        check(np.array_equal(np.bincount([truth[int(g)] for g in U],minlength=5),quota),'U class counts do not satisfy quotas')
        check(not(set(labeled)&set(U) or set(labeled)&set(test) or set(U)&set(test)),'Acquisition leakage')
        excluded=np.setdiff1d(full,U)
        check(len(excluded)==27-len(U),'Incorrect number of excluded acquisitions')
        plans.append(dict(seed=int(seed),fold=int(fold),scenario=scenario,
                          labeled_ids=list(map(int,labeled)),unlabeled_ids=list(map(int,U)),
                          excluded_unlabeled_ids=list(map(int,excluded)),test_ids=list(map(int,test)),
                          quota_unlabeled=list(map(int,quota))))
    return plans


def row_indices(group_ids, ids):
    return np.flatnonzero(np.isin(group_ids,ids))


def fit_preprocess(X,y,L,others):
    check(len(np.unique(y[L]))==5,'A labeled class is missing')
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',RuntimeWarning)
        warnings.simplefilter('ignore',UserWarning)
        scores,_=f_classif(X[L].astype(np.float64),y[L])
    scores=np.nan_to_num(scores,nan=0.,neginf=0.,posinf=np.finfo(np.float64).max)
    rank=np.lexsort((np.arange(X.shape[1]),-np.maximum(scores,0.0)))
    chosen=rank[:K].astype(np.int32)
    scaler=StandardScaler().fit(X[L][:,chosen].astype(np.float64))
    XL=scaler.transform(X[L][:,chosen].astype(np.float64)).astype(np.float32)
    XR=scaler.transform(X[others][:,chosen].astype(np.float64)).astype(np.float32)
    check(np.isfinite(XL).all() and np.isfinite(XR).all(),'Problema de preprocesamiento')
    return XL,XR,chosen


def make_svm(seed):
    return SVC(C=C,kernel='rbf',gamma='scale',class_weight='balanced',probability=True,
               random_state=int(seed),cache_size=512)


def proba(clf,X):
    out=np.zeros((len(X),5),dtype=np.float64)
    out[:,np.asarray(clf.classes_,dtype=int)]=clf.predict_proba(X)
    check(np.isfinite(out).all(),'Non-finite probabilities')
    return out


def train(method,XL,yL,XU,groupsU,seed):
    
    if method=='svm_rbf':
        clf=make_svm(seed);clf.fit(XL,yL);return clf,[]
    check(method=='svm_self_training','Metodo desconocido')
    xt=XL.copy();yt=yL.copy();available=np.unique(groupsU)
    events=[]
    for round_index in range(MAX_ROUNDS):
        clf=make_svm(seed+round_index);clf.fit(xt,yt)
        batches=[];new_labels=[];accepted=[]
        for gid in available:
            rows=np.flatnonzero(groupsU==gid)
            predicted_proba=proba(clf,XU[rows]).mean(axis=0)
            guess=int(np.argmax(predicted_proba));conf=float(predicted_proba[guess])
            if conf>=TAU:
                batches.append(XU[rows]);new_labels.append(np.full(len(rows),guess,dtype=np.int8))
                accepted.append(int(gid))
                events.append({'round':round_index+1,'acquisition_id':int(gid),
                               'pseudo_label':guess,'confidence':conf})
        if not accepted: break
        xt=np.concatenate([xt]+batches,axis=0)
        yt=np.concatenate([yt]+new_labels,axis=0)
        available=np.setdiff1d(available,accepted)
        if len(available)==0: break
    clf=make_svm(seed+100);clf.fit(xt,yt)
    return clf,events


def met(y,p):
    return {'macro_f1':float(f1_score(y,p,average='macro',labels=[0,1,2,3,4],zero_division=0)),
            'accuracy':float(accuracy_score(y,p)),
            'balanced_accuracy':float(balanced_accuracy_score(y,p))}


def migrate_ssl_checkpoint(plan, method, out, original_output, sha, signature, jfile, nfile):
    """Reuse only an exactly matching, hash-verified OLD SSL checkpoint.

    No model is retrained in this branch. Original provenance is recorded.
    """
    if method != 'svm_self_training' or original_output is None:
        return False
    original_folder = (original_output / f"seed_{plan['seed']:03d}" /
                       f"fold_{plan['fold']:02d}" / plan['scenario'])
    src_json = original_folder / f'{method}.json'
    src_npz = original_folder / f'{method}.npz'
    if not src_json.is_file() or not src_npz.is_file():
        return False
    prior = json.loads(src_json.read_text(encoding='utf-8'))
    expected_old = dict(signature)
    expected_old['version'] = OLD_VERSION
    check(prior['signature'] == expected_old,
          f'Original SSL checkpoint has an incompatible signature: {src_json}')
    check(prior['npz_sha256'] == file_sha(src_npz),
          f'Original SSL checkpoint has an incorrect hash: {src_npz}')
    with np.load(src_npz, allow_pickle=False) as z:
        check(set(map(int, z['ids'])) == set(plan['test_ids']),
              f'IDs de test alterados en SSL original: {src_npz}')
        check(len(z['pred']) == 13 and len(z['truth']) == 13,
              'Incomplete OOF data in original SSL checkpoint')
    nfile.parent.mkdir(parents=True, exist_ok=True)
    tmp = nfile.with_name(nfile.name + '.tmp')
    shutil.copyfile(src_npz, tmp)
    os.replace(tmp, nfile)
    migrated = dict(prior)
    migrated['signature'] = signature
    migrated['npz_sha256'] = file_sha(nfile)
    migrated['provenance'] = {
        'operation': 'verified_unchanged_copy_of_existing_SSL_result',
        'source_json': str(src_json),
        'source_npz': str(src_npz),
        'source_npz_sha256': prior['npz_sha256'],
        'source_version': OLD_VERSION,
        'reason': 'Only SVM-RBF calibration seed is corrected; SSL unchanged.',
        'retrained': False,
    }
    write_json(jfile, migrated)
    return True


def run_job(plan,method,X,y,groups,truth,out,sha,original_output=None):
    folder=out/f"seed_{plan['seed']:03d}"/f"fold_{plan['fold']:02d}"/plan['scenario']
    jfile=folder/f'{method}.json';nfile=folder/f'{method}.npz'
    signature={'version':VERSION,'sha256':sha,'plan':plan,'method':method,
               'C':C,'tau':TAU,'max_rounds':MAX_ROUNDS,'K':K}
    if jfile.exists() or nfile.exists():
        check(jfile.is_file() and nfile.is_file(),f'Checkpoint incompleto: {folder}')
        previous=json.loads(jfile.read_text(encoding='utf-8'))
        check(previous['signature']==signature and previous['npz_sha256']==file_sha(nfile),
              f'Checkpoint incompatible: {folder}')
        return False
    if migrate_ssl_checkpoint(plan, method, out, original_output, sha,
                              signature, jfile, nfile):
        return True
    L=row_indices(groups,plan['labeled_ids'])
    U=row_indices(groups,plan['unlabeled_ids'])
    T=row_indices(groups,plan['test_ids'])
    check(len(L)==25*32 and len(T)==13*32 and
          len(U)==len(plan['unlabeled_ids'])*32,'Incomplete windows')
    t0=time.perf_counter()
    xl,xrest,selected=fit_preprocess(X,y,L,np.r_[U,T])
    xu,xt=xrest[:len(U)],xrest[len(U):]
    
    
    model_offset = 21 if method == 'svm_rbf' else 23
    seed=int(plan['seed']*1000000+plan['fold']*10000+
             model_offset*100+(0 if method=='svm_rbf' else 1))
    model,accepted=train(method,xl,y[L],xu,groups[U],seed)
    probs=proba(model,xt)
    gt=np.asarray(plan['test_ids'],dtype=np.int32)
    p=[]
    for g in gt:
        rows=np.flatnonzero(groups[T]==g)
        check(len(rows)==32,'Test incompleto')
        p.append(int(np.argmax(probs[rows].mean(axis=0))))
    p=np.asarray(p,dtype=np.int8)
    t=np.asarray([truth[int(g)] for g in gt],dtype=np.int8)
    seconds=time.perf_counter()-t0
    write_npz(nfile,ids=gt,truth=t,pred=p,selected_features=selected)
    audit=[{**ev,'true_label_posthoc':truth[ev['acquisition_id']],
            'correct_posthoc':int(ev['pseudo_label']==truth[ev['acquisition_id']])}
           for ev in accepted]
    write_json(jfile,{'signature':signature,'npz_sha256':file_sha(nfile),
                      'fold_metrics':met(t,p),'seconds':seconds,
                      'pseudo_events':audit,
                      'provenance':{'operation':'retrained',
                                    'retrained':True,
                                    'model_random_state':seed}})
    return True


def audit_reference_21(out, ref21):
    """Compare per-acquisition predicted labels against Exp21 scenario B.

    Exact supervised equality is the acceptance criterion.
    The FULL27 SSL comparison checks that our migrated SSL results
    remain consistent with the original Exp21 B reference.
    """
    if ref21 is None or not ref21.is_file():
        print('AUDITORIA 21/23 NO EJECUTADA: CSV Exp21 no disponible.')
        return
    def read_rows(path):
        with open(path,encoding='utf-8-sig',newline='') as f:
            return list(csv.DictReader(f))
    original = read_rows(ref21)
    current = read_rows(out/'23_predicciones_oof.csv')
    base = {}
    for row in original:
        if row['scenario']=='B_17H_2F':
            key=(row['method'],int(row['seed']),int(row['fold']),int(row['acquisition_id']))
            check(key not in base,'Predicciones duplicadas en referencia Exp21')
            base[key]=(int(row['true_label']),int(row['predicted_label']))
    check(len(base)==2*5*5*13,
          f'Referencia Exp21 B incompleta: {len(base)} predicciones')
    report=[]
    for scenario in SCENARIOS:
        for method in METHODS:
            if method == 'svm_self_training' and scenario != 'FULL27_pool_completo':
                continue
            rows=[r for r in current if r['scenario']==scenario and r['method']==method]
            equal=0
            diff=[]
            for row in rows:
                key=(method,int(row['seed']),int(row['fold']),int(row['acquisition_id']))
                check(key in base,'Prediction has no experiment 21 reference')
                obs=(int(row['true_label']),int(row['predicted_label']))
                if obs == base[key]:
                    equal+=1
                else:
                    diff.append({'key':str(key),'expected':base[key], 'observed':obs})
            check(len(rows)==325,'Combinacion incompleta en auditoria de igualdad')
            report.append({'scenario':scenario,'method':method,
                           'comparisons':len(rows),'exact_matches':equal,
                           'disagreements':len(diff)})
            if diff:
                write_json(out/f'23_discrepancias_{scenario}_{method}.json', diff)
                raise RuntimeError(f'AUDITORIA NO SUPERADA: {scenario} {method} '
                                   f'{len(diff)} differences with experiment 21. '
                                   f'See 23_discrepancias_*.json')
    write_csv(out/'23_auditoria_equivalencia_21_23.csv',report)
    print('AUDITORIA CRUZADA 21/23 OK: controles supervisados iguales por '
          'acquisition in all four scenarios; SSL FULL27 also matches.')

def consolidate(out,truth):
    by_fold=[];by_seed=[];by_pred=[];by_pseudo=[];by_pair=[]
    fold_tests={f:set(map(int,t)) for f,_,t in outer_splits(np.array(sorted(truth)),truth)}
    for scenario in SCENARIOS:
        for seed in SEEDS:
            gathered={m:{} for m in METHODS}
            for fold in range(1,6):
                folder=out/f'seed_{seed:03d}'/f'fold_{fold:02d}'/scenario
                for method in METHODS:
                    jf=folder/f'{method}.json';nf=folder/f'{method}.npz'
                    if not (jf.is_file() and nf.is_file()):continue
                    j=json.loads(jf.read_text(encoding='utf-8'))
                    check(j['npz_sha256']==file_sha(nf),'Incorrect checkpoint hash')
                    with np.load(nf,allow_pickle=False) as z:
                        ids,t,p=z['ids'],z['truth'],z['pred']
                    check(set(map(int,ids))==fold_tests[fold] and len(ids)==13,'Test OOF incompleto')
                    for gid,real,pred in zip(ids,t,p):
                        gid=int(gid);real=int(real);pred=int(pred)
                        check(gid not in gathered[method],'Acquisition repetida en OOF')
                        check(truth[gid]==real,'Etiqueta OOF no corresponde a dataset')
                        gathered[method][gid]=(real,pred)
                        by_pred.append({'scenario':scenario,'seed':seed,'fold':fold,'method':method,
                                        'acquisition_id':gid,'true_label':real,'predicted_label':pred})
                    by_fold.append({'scenario':scenario,'seed':seed,'fold':fold,'method':method,
                                    **j['fold_metrics'],'seconds':j['seconds']})
                    for ev in j['pseudo_events']:
                        by_pseudo.append({'scenario':scenario,'seed':seed,'fold':fold,'method':method,**ev})
            for method in METHODS:
                if len(gathered[method])==65:
                    order=sorted(gathered[method]);r=[gathered[method][v][0] for v in order];p=[gathered[method][v][1] for v in order]
                    by_seed.append({'scenario':scenario,'seed':seed,'method':method,**met(r,p)})
            if all(len(gathered[m])==65 for m in METHODS):
                f={m:met([gathered[m][v][0] for v in sorted(gathered[m])],[gathered[m][v][1] for v in sorted(gathered[m])])['macro_f1'] for m in METHODS}
                change=sum(gathered['svm_rbf'][v][1]!=gathered['svm_self_training'][v][1] for v in gathered['svm_rbf'])
                by_pair.append({'scenario':scenario,'seed':seed,'svm_macro_f1':f['svm_rbf'],
                                'ssl_macro_f1':f['svm_self_training'],'delta_ssl_minus_svm':f['svm_self_training']-f['svm_rbf'],
                                'n_acquisitions_changed':change})
    write_csv(out/'23_resultados_por_fold.csv',by_fold)
    write_csv(out/'23_resultados_oof_por_semilla.csv',by_seed)
    write_csv(out/'23_predicciones_oof.csv',by_pred)
    write_csv(out/'23_auditoria_pseudoetiquetas.csv',by_pseudo)
    write_csv(out/'23_diferencias_pareadas.csv',by_pair)
    summary=[];paired=[]
    for scenario in SCENARIOS:
        for method in METHODS:
            scores=[r['macro_f1'] for r in by_seed if r['scenario']==scenario and r['method']==method]
            times=[r['seconds'] for r in by_fold if r['scenario']==scenario and r['method']==method]
            audit=[r for r in by_pseudo if r['scenario']==scenario and r['method']==method]
            summary.append({'scenario':scenario,'method':method,'total_labeled':25,
                            'unlabeled_count':27 if scenario.startswith('FULL') else 19,
                            'n_complete_seeds':len(scores),
                            'macro_f1_mean':float(np.mean(scores)) if scores else '',
                            'macro_f1_sd':float(np.std(scores,ddof=1)) if len(scores)>1 else '',
                            'seconds_per_fold_mean':float(np.mean(times)) if times else '',
                            'pseudo_accepted_events':len(audit),
                            'pseudo_correct_events':sum(int(a['correct_posthoc']) for a in audit)})
        diffs=np.array([r['delta_ssl_minus_svm'] for r in by_pair if r['scenario']==scenario],dtype=float)
        paired.append({'scenario':scenario,'n_complete_seed_pairs':len(diffs),
                       'mean_delta':float(diffs.mean()) if len(diffs) else '',
                       'sd_delta':float(diffs.std(ddof=1)) if len(diffs)>1 else '',
                       'positive_seeds':int(np.sum(diffs>1e-12)),
                       'ties':int(np.sum(np.abs(diffs)<=1e-12)),
                       'negative_seeds':int(np.sum(diffs < -1e-12))})
    write_csv(out/'23_tabla_principal.csv',summary)
    write_csv(out/'23_resumen_pareado.csv',paired)
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig,ax=plt.subplots(figsize=(10,5.5))
        xx=np.arange(4)
        for i,method in enumerate(METHODS):
            data=[r for r in summary if r['method']==method]
            means=[float(r['macro_f1_mean']) if r['macro_f1_mean']!='' else np.nan for r in data]
            sds=[float(r['macro_f1_sd']) if r['macro_f1_sd']!='' else 0 for r in data]
            ax.errorbar(xx + (i-0.5)*0.10,means,yerr=sds,fmt='o-',capsize=4,label=method)
        ax.set_xticks(xx,labels=['Solo sanas\n19 U','Mezcla ~real\n19 U','Enriquecido en fallas\n19 U','Pool completo\n27 U'])
        ax.set(ylabel='Acquisition-level OOF macro-F1',title='U composition; 25 fixed labels')
        ax.grid(axis='y',alpha=0.2);ax.legend();fig.tight_layout()
        fig.savefig(out/'23_curva_composicion_U.png',dpi=250)
        fig.savefig(out/'23_curva_composicion_U.pdf')
        plt.close(fig)
    except ImportError:
        print('Matplotlib unavailable: CSV files were generated')
    return len(by_fold),len(by_seed),len(by_pair)


def main():
    pa=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    pa.add_argument('--source',type=Path,default=SOURCE)
    pa.add_argument('--output',type=Path,default=OUT)
    pa.add_argument('--audit-only',action='store_true')
    pa.add_argument('--max-jobs',type=int,default=0)
    pa.add_argument('--original-output',type=Path,default=OLD_OUT,
                    help='Original experiment 23 results for reusing SSL without changes')
    pa.add_argument('--reference21',type=Path,default=REF21,
                    help='Original OOF predictions from scenario B of experiment 21')
    args=pa.parse_args()
    check(args.max_jobs>=0,'--max-jobs debe ser >=0')
    print('='*78)
    print('EXPERIMENT 23 - UNLABELED POOL COMPOSITION')
    print('Version:',VERSION,'scikit-learn:',sklearn.__version__)
    print('Source:',args.source,'\nDestino:',args.output)
    X,y,groups,ids,truth=load_dataset(args.source)
    sha=file_sha(args.source)
    plans=[]
    folds=list(outer_splits(ids,truth))
    for seed in SEEDS:
        for fold,dev,test in folds:
            plans.extend(plans_for(dev,test,truth,seed,fold))
    check(len(plans)==100,'Incorrect plan: expected 100 configurations')
    for seed in SEEDS:
        for fold in range(1,6):
            subset=[p for p in plans if p['seed']==seed and p['fold']==fold]
            check(len(subset)==4,'Missing scenarios')
            check(all(p['labeled_ids']==subset[0]['labeled_ids'] for p in subset),'L variable: experimento invalido')
            check(set(subset[0]['unlabeled_ids']).issubset(set(subset[3]['unlabeled_ids'])),'H19 no esta incluido en FULL')
    print('Dataset:',X.shape,'acquisitions:',len(ids),'SHA256:',sha)
    print('Planes:',len(plans),'trabajos:',len(plans)*len(METHODS))
    print('L labels: 17 healthy + 2 per fault class = 25; FIXED within each fold/seed')
    print('U principal: H19=19H, MIX19=13H+6F, F19=11H+8F; adicional FULL27=19H+8F')
    manifest={'version':VERSION,'sha256':sha,'dataset':str(args.source),
              'python':platform.python_version(),'sklearn':sklearn.__version__,
              'seeds':list(SEEDS),'outer_seed':OUTER_SEED,'C':C,'tau':TAU,
              'max_pseudo_rounds':MAX_ROUNDS,'K':K,'plan':plans,
              'notes':'REVISED: SVM calibration random_state aligned to Experiment21 (21*100). SSL checkpoints reuse verified original Exp23 (23*100+1); no SSL predictions modified. Main U=19; FULL27 supplementary.'}
    
    if args.original_output.is_dir() and (args.original_output/'23_manifiesto.json').is_file():
        legacy=json.loads((args.original_output/'23_manifiesto.json').read_text(encoding='utf-8'))
        check(legacy['version']==OLD_VERSION and legacy['sha256']==sha and legacy['plan']==plans,
              'The original experiment 23 does not match the current plans/dataset')
        print('Original SSL results found and manifest validated:',args.original_output)
    else:
        print('Original results unavailable: SSL will be refitted using the same seed.')
    args.output.mkdir(parents=True,exist_ok=True)
    manifest_path=args.output/'23_manifiesto.json'
    if manifest_path.exists():
        old=json.loads(manifest_path.read_text(encoding='utf-8'))
        check(all(old.get(k)==manifest[k] for k in ('version','sha256','C','tau','K','plan')),
              'Manifiesto incompatible: usa un --output distinto')
    else:write_json(manifest_path,manifest)
    if args.audit_only:
        print('AUDIT OK - SIN ENTRENAMIENTOS')
        return
    new=0
    for plan in plans:
        for method in METHODS:
            if run_job(plan,method,X,y,groups,truth,args.output,sha,args.original_output):
                new+=1
                print(f"[{new}] fold={plan['fold']} seed={plan['seed']} {plan['scenario']} {method} COMPLETADO",flush=True)
            if args.max_jobs and new>=args.max_jobs:
                print('Partial results (fold, seed, pairs):',consolidate(args.output,truth))
                return
    print('FINALIZADO (fold, seed, pares):',consolidate(args.output,truth))
    audit_reference_21(args.output,args.reference21)
    print('Results:',args.output)


if __name__=='__main__':
    main()
