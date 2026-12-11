"""Compare SSL committees against matched supervised controls."""


import argparse
import csv
import hashlib
import importlib.util
import json
import os
import sys
import time
import traceback
from pathlib import Path
import numpy as np
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.svm import SVC

ROOT = Path(__file__).resolve().parents[1]
SCRIPT15 = ROOT / 'scripts' / '15_robustez_multisemilla.py'
OLD = ROOT / '08_robustez_multisemilla'
OUT = ROOT / '09_ssl_comparacion_equitativa'
METHODS = ('et_self', 'tri_supervised', 'tri_ssl', 'co_supervised', 'co_ssl')
GRIDS = {
 'et_self': ({'threshold':.85}, {'threshold':.95}),
 'tri_supervised': ({'C':1.}, {'C':10.}),
 'tri_ssl': ({'C':1.,'threshold':.85}, {'C':10.,'threshold':.95}),
 'co_supervised': ({'C':1.}, {'C':10.}),
 'co_ssl': ({'C':1.,'threshold':.85}, {'C':10.,'threshold':.95}),
}
VERSION = '16_v1_acquisition_level_20261117'


def check(ok, msg):
    if not bool(ok): raise RuntimeError(msg)


def digest(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for block in iter(lambda: f.read(4*1024*1024),b''): h.update(block)
    return h.hexdigest()


def json_save(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp=path.with_suffix('.tmp')
    with open(tmp,'w',encoding='utf-8') as f:
        json.dump(obj,f,indent=2,ensure_ascii=False,allow_nan=False)
    os.replace(tmp,path)


def npz_save(path, **arrays):
    tmp=path.with_suffix('.tmp')
    with open(tmp,'wb') as f: np.savez_compressed(f,**arrays)
    os.replace(tmp,path)


def csv_save(path, rows):
    if not rows: return
    tmp=path.with_suffix('.tmp')
    with open(tmp,'w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    os.replace(tmp,path)


def load_15():
    check(SCRIPT15.is_file(),f'Script 15 not found: {SCRIPT15}')
    spec=importlib.util.spec_from_file_location('comparacion_15_base',SCRIPT15)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    check(module.SEEDS==(11,22,33,44,55) and module.BUDGETS==(12,16,20),
          'The budgets in script 15 have changed')
    return module


def svm(C,seed):
    return SVC(C=C,kernel='rbf',gamma='scale',class_weight='balanced',
               probability=True,random_state=seed,cache_size=512)


def et(seed):
    return ExtraTreesClassifier(n_estimators=300,min_samples_leaf=1,
             class_weight='balanced',random_state=seed,n_jobs=4)


def predict_one(model,arr):
    raw=model.predict_proba(arr)
    p=np.zeros((len(arr),5),dtype=np.float64)
    p[:,np.asarray(model.classes_,dtype=int)]=raw
    check(np.isfinite(p).all(),'Non-finite probabilities')
    return p


def predict_average(models,arr,views=None):
    if views is None: views=[np.arange(arr.shape[1]) for _ in models]
    return np.mean([predict_one(m,arr[:,v]) for m,v in zip(models,views)],axis=0)


def group_bootstrap(L,g,rng):
    unique=np.unique(g[L]); picked=rng.choice(unique,size=len(unique),replace=True)
    return np.concatenate([L[g[L]==gid] for gid in picked])


def fit_committee(method,cfg,X,y,g,L,U,seed):
    """All three methods assign pseudo-labels to every window in a group simultaneously."""
    rng=np.random.default_rng(seed)
    C=cfg.get('C',1.0)
    if method=='et_self':
        train_idx=L.copy(); train_y=y[L].copy()
        remaining=np.unique(g[U]); accepted=0
        for iteration in range(4):
            model=et(seed+iteration).fit(X[train_idx],train_y)
            additions=[]; pseudo=[]
            for gid in remaining:
                ii=U[g[U]==gid]
                p=predict_one(model,X[ii]).mean(axis=0)
                cl=int(p.argmax())
                if p[cl]>=cfg['threshold']:
                    additions.append(ii);pseudo.extend([cl]*len(ii))
            if not additions: break
            add=np.concatenate(additions)
            train_idx=np.r_[train_idx,add];train_y=np.r_[train_y,np.array(pseudo,dtype=int)]
            accepted+=len(additions)
            remaining=np.setdiff1d(remaining,g[add])
        model=et(seed+10).fit(X[train_idx],train_y)
        return lambda A:predict_one(model,A), accepted

    if method.startswith('tri_'):
        views=[np.arange(X.shape[1])]*3
        samples=[group_bootstrap(L,g,rng) for _ in range(3)]
    else:
        
        views=[np.arange(0,X.shape[1],2),np.arange(1,X.shape[1],2)]
        samples=[L.copy(),L.copy()]
    n=len(samples)
    labels=[y[s].copy() for s in samples]
    accepted=set()
    steps=0 if method.endswith('supervised') else 3
    for it in range(steps+1):
        models=[svm(C,seed+100*i+it).fit(X[s][:,views[i]],labels[i]) for i,s in enumerate(samples)]
        if it==steps:break
        
        
        additions=[];pseudo=[]
        for gid in np.unique(g[U]):
            if int(gid) in accepted:continue
            idx=U[g[U]==gid]
            means=np.array([predict_one(m,X[idx][:,v]).mean(axis=0)
                            for m,v in zip(models,views)])
            choices=means.argmax(axis=1)
            vals,counts=np.unique(choices,return_counts=True)
            cls=int(vals[np.argmax(counts)])
            agree=int(np.max(counts))
            required=2 if n==3 else 2
            confidence=float(means[:,cls].mean())
            if agree>=required and confidence>=cfg['threshold']:
                additions.append(idx);pseudo.append(cls);accepted.add(int(gid))
        if not additions:break
        
        add_idx=np.concatenate(additions)
        add_y=np.concatenate([np.full(len(ii),cl,dtype=int)
                              for ii,cl in zip(additions,pseudo)])
        for i in range(n):
            samples[i]=np.r_[samples[i],add_idx]
            labels[i]=np.r_[labels[i],add_y]
    
    models=[svm(C,seed+100*i+99).fit(X[s][:,views[i]],labels[i]) for i,s in enumerate(samples)]
    return lambda A:predict_average(models,A,views),len(accepted)


def transform_from_15(base,folder,X,g,L,seed,fold,budget,source_hash):
    """Reuse the exact Top-K selection and StandardScaler from run 15."""
    pp=folder/'preprocessing.npz'; meta=folder/'preprocessing.json'
    check(pp.is_file() and meta.is_file(),f'Missing preprocessing from run 15: {folder}')
    obj=json.loads(meta.read_text(encoding='utf-8'))
    check(obj['sha256']==digest(pp),'Hash preprocesamiento incompatible')
    sig=obj['signature']
    check(sig['source_sha256']==source_hash and sig['seed']==seed
          and sig['fold']==fold and sig['budget']==budget
          and sig['labeled_ids']==sorted(map(int,np.unique(g[L]))),
          'Labeled set or source does not match')
    with np.load(pp,allow_pickle=False) as z:
        idx,mu,scale,original=z['idx'],z['mu'],z['scale'],z['labeled_idx']
    check(np.array_equal(original,L),'L ordering/indices incompatible with script 15')
    check(idx.shape==mu.shape==scale.shape==(1024,) and (scale>0).all(),
          'Preprocesamiento invalido')
    xx=((X[:,idx].astype(np.float64)-mu)/scale).astype(np.float32)
    check(np.isfinite(xx).all(),'X escalado invalido')
    return xx,digest(pp)


def evaluate(base,method,xx,y,g,L,U,V,T,seed,fold,budget,source_hash,prep_hash):
    dest=OUT/f'seed_{seed:03d}'/f'fold_{fold:02d}'/f'L_{budget:02d}'
    dest.mkdir(parents=True,exist_ok=True)
    reportpath=dest/f'{method}.json'; predpath=dest/f'{method}.npz'
    signature={'version':VERSION,'source_sha256':source_hash,'preprocess_sha256':prep_hash,
               'method':method,'seed':seed,'fold':fold,'budget':budget,
               'labeled_ids':sorted(map(int,np.unique(g[L]))),
               'unlabeled_ids':sorted(map(int,np.unique(g[U])))}
    if reportpath.exists() or predpath.exists():
        check(reportpath.is_file() and predpath.is_file(),f'Partial output: {reportpath}')
        obj=json.loads(reportpath.read_text(encoding='utf-8'))
        check(obj.get('signature')==signature and obj['pred_sha256']==digest(predpath),
              'Existing report is incompatible')
        return obj,False
    trial=[]
    for ci,cfg in enumerate(GRIDS[method]):
        start=time.perf_counter()
        model_seed=seed*10000+fold*100+budget+ci
        try:
            pred,naccepted=fit_committee(method,cfg,xx,y,g,L,U,model_seed)
            _,yt,yp=base.aggregate(y[V],g[V],pred(xx[V]))
            score=base.measures(yt,yp)
            trial.append({'config':cfg,'id':ci,'seed':model_seed,'validation':score,
                          'pseudo_acquisitions':naccepted,'seconds':round(time.perf_counter()-start,3)})
        except Exception as e:
            trial.append({'config':cfg,'id':ci,'seed':model_seed,'error':str(e)})
    ok=[r for r in trial if 'validation' in r]
    json_save(dest/f'{method}_validation.json',{'signature':signature,'trials':trial})
    check(ok,f'No existe configuracion valida de {method}')
    best=max(ok,key=lambda r:(r['validation']['macro_f1'],r['validation']['accuracy'],-r['id']))
    start=time.perf_counter()
    predictor,accepted=fit_committee(method,best['config'],xx,y,g,L,U,best['seed'])
    probs=predictor(xx[T]); ids,yt,yp=base.aggregate(y[T],g[T],probs)
    metrics=base.measures(yt,yp)
    npz_save(predpath,ids=ids,truth=yt,pred=yp,test_window_idx=T,
             window_pred=probs.argmax(axis=1),window_true=y[T])
    obj={'status':'completed','signature':signature,'selected_config':best['config'],
         'validation':best['validation'],'test':metrics,'pseudo_acquisitions':accepted,
         'seconds_test_fit':round(time.perf_counter()-start,3),
         'trials':trial,'pred_sha256':digest(predpath)}
    json_save(reportpath,obj)
    return obj,True


def summarize(base):
    rows=[];oof=[];paired=[]
    for seed in base.SEEDS:
        for budget in base.BUDGETS:
            for method in METHODS:
                preds={}
                for fold in range(1,6):
                    folder=OUT/f'seed_{seed:03d}'/f'fold_{fold:02d}'/f'L_{budget:02d}'
                    rp=folder/f'{method}.json';pn=folder/f'{method}.npz'
                    if not(rp.is_file() and pn.is_file()): continue
                    r=json.loads(rp.read_text(encoding='utf-8'))
                    with np.load(pn,allow_pickle=False) as a:
                        for gid,yt,yp in zip(a['ids'],a['truth'],a['pred']):
                            check(int(gid) not in preds,'Grupo de test duplicado')
                            preds[int(gid)]=(int(yt),int(yp))
                    rows.append({'seed':seed,'budget':budget,'fold':fold,'method':method,
                                 'macro_f1':r['test']['macro_f1'],
                                 'validation_macro_f1':r['validation']['macro_f1'],
                                 'pseudo_acquisitions':r['pseudo_acquisitions'],
                                 'seconds_test_fit':r['seconds_test_fit']})
                if len(preds)==65:
                    truth,pred=zip(*(preds[k] for k in sorted(preds)))
                    metrics=base.measures(np.array(truth),np.array(pred))
                    oof.append({'seed':seed,'budget':budget,'method':method,
                                'oof_macro_f1':metrics['macro_f1'],
                                'oof_accuracy':metrics['accuracy']})
            
            old=OLD/'resumen_por_semilla.csv'
            if old.is_file():
                with open(old,encoding='utf-8-sig',newline='') as f:
                    matches=[r for r in csv.DictReader(f) if int(r['seed'])==seed and int(r['budget'])==budget]
                for item in matches:
                    if item['method'] in ('svm_rbf','svm_self_training','extratrees'):
                        oof.append({'seed':seed,'budget':budget,'method':item['method'],
                                   'oof_macro_f1':float(item['oof_macro_f1']),
                                   'oof_accuracy':float(item['oof_accuracy'])})
    lookup={(r['seed'],r['budget'],r['method']):r for r in oof}
    for seed in base.SEEDS:
        for budget in base.BUDGETS:
            for method,control in (('et_self','extratrees'),('tri_ssl','tri_supervised'),
                                    ('co_ssl','co_supervised'),('tri_ssl','svm_rbf'),
                                    ('co_ssl','svm_rbf')):
                a=lookup.get((seed,budget,method));b=lookup.get((seed,budget,control))
                if a and b:
                    paired.append({'seed':seed,'budget':budget,'method':method,'control':control,
                                   'delta_oof_macro_f1':a['oof_macro_f1']-b['oof_macro_f1']})
    csv_save(OUT/'resultados_fold.csv',rows)
    csv_save(OUT/'resumen_semilla.csv',oof)
    csv_save(OUT/'diferencias_pareadas.csv',paired)
    summary=[]
    for budget in base.BUDGETS:
        for method in sorted(set(r['method'] for r in oof)):
            v=np.array([r['oof_macro_f1'] for r in oof if r['budget']==budget and r['method']==method])
            if len(v):summary.append({'budget':budget,'method':method,'n_seeds':len(v),
                                      'macro_f1_mean':float(v.mean()),
                                      'macro_f1_sd':float(v.std(ddof=1)) if len(v)>1 else 0.})
    csv_save(OUT/'resumen_robustez.csv',summary)
    return len(rows),len(oof)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--audit-only',action='store_true')
    parser.add_argument('--max-jobs',type=int,default=0)
    args=parser.parse_args();check(args.max_jobs>=0,'max-jobs invalido')
    t0=time.perf_counter();base=load_15()
    X,y,g,ids,exp_y,lk=base.load_data()
    hash_source=digest(base.SOURCE)
    check(OLD.is_dir(),'Ejecutar primero script 15')
    status_path=OLD/'estado_ejecucion.json'
    check(status_path.is_file(),'No hay estado del script 15')
    old_status=json.loads(status_path.read_text(encoding='utf-8'))
    check(old_status['source_sha256']==hash_source and old_status['completed_fold_models']==300,
          'Script 15 is incomplete or uses a different input source')
    for seed in base.SEEDS:
        for fold,train,val,test in base.folds(ids,exp_y):
            for budget,(lab,unlab) in base.nested(train,lk,seed,fold).items():
                L=np.flatnonzero(np.isin(g,lab));U=np.flatnonzero(np.isin(g,unlab))
                old=OLD/f'seed_{seed:03d}'/f'fold_{fold:02d}'/f'L_{budget:02d}'
                check((old/'preprocessing.npz').is_file(),'Missing preprocesamiento '+str(old))
                check(len(L)==budget*32 and len(U)==(39-budget)*32,'Presupuesto alterado')
    OUT.mkdir(parents=True,exist_ok=True)
    print('AUDIT OK | Same input, folds, seeds, L/U, and Top-K as script 15',flush=True)
    if args.audit_only:return
    nnew=0; stop=False
    try:
        for seed in base.SEEDS:
            if stop:break
            for fold,train,val,test in base.folds(ids,exp_y):
                if stop:break
                budgets=base.nested(train,lk,seed,fold)
                for budget,(lab,unlab) in budgets.items():
                    if stop:break
                    L,U,V,T=(np.flatnonzero(np.isin(g,group)) for group in (lab,unlab,val,test))
                    folder=OLD/f'seed_{seed:03d}'/f'fold_{fold:02d}'/f'L_{budget:02d}'
                    xx,prep_hash=transform_from_15(base,folder,X,g,L,seed,fold,budget,hash_source)
                    for method in METHODS:
                        if args.max_jobs and nnew>=args.max_jobs:
                            stop=True;break
                        try:
                            r,new=evaluate(base,method,xx,y,g,L,U,V,T,seed,fold,budget,hash_source,prep_hash)
                            if new:nnew+=1
                            print(f'seed={seed:02} fold={fold} L={budget:02} | {method:15} | '
                                  f'F1={r["test"]["macro_f1"]:.4f} | pseudo={r["pseudo_acquisitions"]}',flush=True)
                        except Exception as exc:
                            folder_err=OUT/'errors';folder_err.mkdir(exist_ok=True)
                            json_save(folder_err/f'error_{seed}_{fold}_{budget}_{method}.json',
                                      {'error':str(exc),'traceback':traceback.format_exc()})
                            print(f'[ERROR] seed={seed} fold={fold} L={budget} method={method}: {exc}',flush=True)
                    del xx
    finally:
        done,noof=summarize(base)
        json_save(OUT/'estado_ejecucion.json',{'version':VERSION,'source_sha256':hash_source,
           'models_completed':done,'models_expected':5*5*3*len(METHODS),
           'oof_rows_including_old':noof,
           'seconds_this_execution':round(time.perf_counter()-t0,3),
           'same_windows_and_acquisition_pseudolabeling':True,
           'reference':'script15 same folds, assignment, preprocessing and validation'})
        print(f'RESUMEN: {done}/{5*5*3*len(METHODS)} new models | '
              f'{time.perf_counter()-t0:.1f} s',flush=True)

if __name__=='__main__':main()
