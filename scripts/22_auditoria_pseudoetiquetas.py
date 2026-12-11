"""Audit pseudo-label acceptance and correctness."""


import argparse
import csv
import hashlib
import importlib.util
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / 'scripts'
D15 = ROOT / '08_robustez_multisemilla'
D16 = ROOT / '09_ssl_comparacion_equitativa'
OUT = ROOT / '16_auditoria_pseudoetiquetas'
METHODS = ('svm_self_training', 'et_self', 'tri_ssl', 'co_ssl')
SEEDS = (11, 22, 33, 44, 55)
BUDGETS = (12, 16, 20)


def need(condition, message):
    if not bool(condition):
        raise RuntimeError(message)


def digest(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''): h.update(block)
    return h.hexdigest()


def import_script(path, name):
    need(path.is_file(),f'Does not exist: {path}')
    spec=importlib.util.spec_from_file_location(name,path)
    mod=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def jload(path):
    need(path.is_file(),f'Missing report: {path}')
    return json.loads(path.read_text(encoding='utf-8'))


def csv_write(path, rows, columns):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=columns)
        w.writeheader()
        w.writerows(rows)


def load_npz(path):
    need(path.is_file(),f'Missing NPZ: {path}')
    with np.load(path,allow_pickle=False) as z:
        return {k:z[k].copy() for k in z.files}


def selected_trial(report,method):
    trial_key='validation_trials' if method=='svm_self_training' else 'trials'
    matches=[r for r in report[trial_key]
             if r.get('config')==report['selected_config'] and 'validation' in r]
    need(bool(matches),f'No selected seed found for {method}')
    return max(matches,key=lambda r:(r['validation']['macro_f1'],
             r['validation']['accuracy'],-r.get('config_id',r.get('id',0))))


def event(method,seed,fold,budget,iteration,gid,pseudo,truth,confidence,
          pool_size,agree,threshold):
    return {'method':method,'seed':seed,'fold':fold,'budget':budget,
            'iteration':iteration,'acquisition_id':int(gid),
            'pseudo_class':int(pseudo),'true_class':int(truth),
            'correct':int(pseudo==truth),'confidence':float(confidence),
            'threshold':float(threshold),'agreement':int(agree),
            'pool_size_before_round':int(pool_size)}


def replay_svm(base,XX,y,g,L,U,cfg,model_seed,seed,fold,budget,ground_truth):
    """Reproduce 15.fit_predictor(svm_self_training) with additional logging."""
    tx=XX[L].copy(); ty=y[L].copy(); XU=XX[U];gU=g[U]
    remaining=np.ones(len(U),dtype=bool)
    events=[];rounds=[]
    for rnd in range(4):
        model=base.svm(cfg,model_seed+rnd).fit(tx,ty)
        idx=np.flatnonzero(remaining)
        if len(idx)==0:break
        p=base.aligned(model,XU[idx]); selected={}; candidates=len(np.unique(gU[idx]))
        for gid in np.unique(gU[idx]):
            avg=p[gU[idx]==gid].mean(axis=0)
            cl=int(avg.argmax()); confidence=float(avg[cl])
            if confidence>=cfg['threshold']:
                selected[int(gid)]=cl
                events.append(event('svm_self_training',seed,fold,budget,rnd+1,gid,
                         cl,ground_truth[int(gid)],confidence,candidates,1,cfg['threshold']))
        rounds.append({'method':'svm_self_training','seed':seed,'fold':fold,'budget':budget,
                       'iteration':rnd+1,'candidates':candidates,'accepted':len(selected)})
        if not selected:break
        chosen=idx[np.isin(gU[idx],list(selected))]
        tx=np.concatenate((tx,XU[chosen]))
        ty=np.concatenate((ty,np.array([selected[int(v)] for v in gU[chosen]],dtype=np.int8)))
        remaining[chosen]=False
    model=base.svm(cfg,model_seed+10).fit(tx,ty)
    return lambda A:base.aligned(model,A),events,rounds


def replay_committee(committee,method,XX,y,g,L,U,cfg,model_seed,seed,fold,budget,ground_truth):
    """Reproduce 16.fit_committee while auditing accepted acquisitions."""
    events=[];rounds=[]
    if method=='et_self':
        train_idx=L.copy();train_y=y[L].copy()
        remaining=np.unique(g[U]); threshold=cfg['threshold']
        for iteration in range(4):
            model=committee.et(model_seed+iteration).fit(XX[train_idx],train_y)
            additions=[];pseudo=[]; candidates=len(remaining)
            for gid in remaining:
                ii=U[g[U]==gid]
                p=committee.predict_one(model,XX[ii]).mean(axis=0)
                cl=int(p.argmax()); conf=float(p[cl])
                if conf>=threshold:
                    additions.append(ii);pseudo.extend([cl]*len(ii))
                    events.append(event(method,seed,fold,budget,iteration+1,gid,cl,
                            ground_truth[int(gid)],conf,candidates,1,threshold))
            rounds.append({'method':method,'seed':seed,'fold':fold,'budget':budget,
                           'iteration':iteration+1,'candidates':candidates,'accepted':len(additions)})
            if not additions:break
            add=np.concatenate(additions)
            train_idx=np.r_[train_idx,add]
            train_y=np.r_[train_y,np.array(pseudo,dtype=int)]
            remaining=np.setdiff1d(remaining,g[add])
        model=committee.et(model_seed+10).fit(XX[train_idx],train_y)
        return lambda A:committee.predict_one(model,A),events,rounds

    rng=np.random.default_rng(model_seed)
    C=cfg.get('C',1.)
    if method=='tri_ssl':
        views=[np.arange(XX.shape[1])]*3
        samples=[committee.group_bootstrap(L,g,rng) for _ in range(3)]
    elif method=='co_ssl':
        views=[np.arange(0,XX.shape[1],2),np.arange(1,XX.shape[1],2)]
        samples=[L.copy(),L.copy()]
    else:raise ValueError(method)
    labels=[y[s].copy() for s in samples]
    accepted=set(); n=len(samples)
    for it in range(4):
        models=[committee.svm(C,model_seed+100*i+it).fit(XX[s][:,views[i]],labels[i])
                for i,s in enumerate(samples)]
        if it==3:break
        additions=[];pseudo=[]
        candidates=len(set(map(int,np.unique(g[U])))-accepted)
        for gid in np.unique(g[U]):
            if int(gid) in accepted:continue
            ii=U[g[U]==gid]
            means=np.array([committee.predict_one(m,XX[ii][:,v]).mean(axis=0)
                            for m,v in zip(models,views)])
            choices=means.argmax(axis=1)
            vals,counts=np.unique(choices,return_counts=True)
            cl=int(vals[np.argmax(counts)])
            agree=int(np.max(counts))
            conf=float(means[:,cl].mean())
            if agree>=2 and conf>=cfg['threshold']:
                additions.append(ii);pseudo.append(cl);accepted.add(int(gid))
                events.append(event(method,seed,fold,budget,it+1,gid,cl,
                              ground_truth[int(gid)],conf,candidates,agree,cfg['threshold']))
        rounds.append({'method':method,'seed':seed,'fold':fold,'budget':budget,
                       'iteration':it+1,'candidates':candidates,'accepted':len(additions)})
        if not additions:break
        add_idx=np.concatenate(additions)
        add_y=np.concatenate([np.full(len(ii),cl,dtype=int)
                              for ii,cl in zip(additions,pseudo)])
        for i in range(n):
            samples[i]=np.r_[samples[i],add_idx]
            labels[i]=np.r_[labels[i],add_y]
    models=[committee.svm(C,model_seed+100*i+99).fit(XX[s][:,views[i]],labels[i])
            for i,s in enumerate(samples)]
    return lambda A:committee.predict_average(models,A,views),events,rounds


def audit_case(base,committee,X,y,g,lookup,seed,fold,budget,train,val,test):
    d15=D15/f'seed_{seed:03d}'/f'fold_{fold:02d}'/f'L_{budget:02d}'
    d16=D16/f'seed_{seed:03d}'/f'fold_{fold:02d}'/f'L_{budget:02d}'
    pp=d15/'preprocessing.npz'
    pre=load_npz(pp)
    sig=jload(d15/'preprocessing.json')
    need(sig['sha256']==digest(pp),'Preprocessing SHA256 does not match')
    L=np.asarray(pre['labeled_idx'],dtype=int)
    lab_ids,unlab_ids=base.nested(train,lookup,seed,fold)[budget]
    need(np.array_equal(np.sort(np.unique(g[L])),lab_ids),'Original labeled set does not match split')
    U=np.flatnonzero(np.isin(g,unlab_ids))
    T=np.flatnonzero(np.isin(g,test))
    need(len(L)==budget*32 and len(U)==(39-budget)*32 and len(T)==416,
         'Incorrect window counts in L/U/T')
    need(not(set(g[L])&set(g[U]) or set(g[L])&set(g[T]) or set(g[U])&set(g[T])),
         'Fuga entre conjuntos')
    XX=((X[:,pre['idx']].astype(np.float64)-pre['mu'])/pre['scale']).astype(np.float32)
    need(XX.shape==(2080,1024) and np.isfinite(XX).all(),'Caracteristicas transformadas invalidas')
    events=[]; rounds=[]; verifications=[]
    for method in METHODS:
        folder=d15 if method=='svm_self_training' else d16
        prefix='FINAL_' if method=='svm_self_training' else ''
        report=jload(folder/f'{prefix}{method}.json')
        path=folder/f'{prefix}{method}.npz'
        stored=load_npz(path)
        need(report['pred_sha256']==digest(path),f'Hash de predicciones distinto: {path}')
        need(report['signature']['seed']==seed and report['signature']['fold']==fold and
             report['signature']['budget']==budget,f'Firma inconsistente: {path}')
        chosen=selected_trial(report,method)
        cfg=report['selected_config']; model_seed=int(chosen['seed'])
        if method=='svm_self_training':
            predictor,recorded,steps=replay_svm(base,XX,y,g,L,U,cfg,model_seed,
                                                seed,fold,budget,lookup)
        else:
            predictor,recorded,steps=replay_committee(committee,method,XX,y,g,L,U,cfg,
                                                      model_seed,seed,fold,budget,lookup)
        probs=predictor(XX[T]); ids,yt,yp=base.aggregate(y[T],g[T],probs)
        ok=(np.array_equal(ids,stored['ids']) and
            np.array_equal(yt,stored['truth']) and
            np.array_equal(yp,stored['pred']) and
            np.array_equal(probs.argmax(axis=1),stored['window_pred']) and
            np.array_equal(T,stored['test_window_idx']))
        
        
        prior_accepted=report.get('pseudo_acquisitions')
        if prior_accepted is not None:
            ok=ok and int(prior_accepted)==len(recorded)
        verification={'method':method,'seed':seed,'fold':fold,'budget':budget,
                      'reproduced':int(ok),'accepted':len(recorded),
                      'original_accepted':prior_accepted,
                      'C':cfg.get('C',''),'threshold':cfg.get('threshold',''),
                      'test_window_matches':int(np.sum(probs.argmax(axis=1)==stored['window_pred'])),
                      'test_window_total':len(T)}
        verifications.append(verification)
        if not ok:
            raise RuntimeError('REPRODUCCION FALLIDA: '+json.dumps(verification,ensure_ascii=False)+
                               '. Events for this case are not reported.')
        
        events.extend(recorded);rounds.extend(steps)
        print(f'OK seed={seed:02d} fold={fold} L={budget} {method}: '
              f'{len(recorded)} aceptadas; {sum(v["correct"] for v in recorded)} correctas',flush=True)
    return events,rounds,verifications


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--seed',type=int,choices=SEEDS)
    ap.add_argument('--fold',type=int,choices=range(1,6))
    ap.add_argument('--budget',type=int,choices=BUDGETS,default=12)
    ap.add_argument('--all',action='store_true',help='Run all budgets')
    args=ap.parse_args()
    base=import_script(SCRIPTS/'15_robustez_multisemilla.py','ieee22_base15')
    committee=import_script(SCRIPTS/'16_comparacion_ssl_equitativa.py','ieee22_base16')
    X,y,g,ids,exp_y,lookup=base.load_data()
    folds=list(base.folds(ids,exp_y))
    budgets=BUDGETS if args.all else (args.budget,)
    seeds=(args.seed,) if args.seed is not None else SEEDS
    selected_folds=[x for x in folds if args.fold is None or x[0]==args.fold]
    OUT.mkdir(parents=True,exist_ok=True)
    all_events=[];all_rounds=[];all_verify=[]
    errors=[]
    for budget in budgets:
        for seed in seeds:
            for fold,train,val,test in selected_folds:
                try:
                    e,r,v=audit_case(base,committee,X,y,g,lookup,seed,fold,budget,train,val,test)
                    all_events.extend(e);all_rounds.extend(r);all_verify.extend(v)
                except Exception as exc:
                    errors.append({'budget':budget,'seed':seed,'fold':fold,'error':str(exc)})
                    print(f'ERROR seed={seed} fold={fold} L={budget}: {exc}',flush=True)
    
    ecols=['method','seed','fold','budget','iteration','acquisition_id','pseudo_class',
           'true_class','correct','confidence','threshold','agreement','pool_size_before_round']
    rcols=['method','seed','fold','budget','iteration','candidates','accepted']
    vcols=['method','seed','fold','budget','reproduced','accepted','original_accepted',
           'C','threshold','test_window_matches','test_window_total']
    csv_write(OUT/'22_pseudoetiquetas_por_adquisicion.csv',all_events,ecols)
    csv_write(OUT/'22_rondas.csv',all_rounds,rcols)
    csv_write(OUT/'22_reproducciones.csv',all_verify,vcols)
    csv_write(OUT/'22_errores.csv',errors,['budget','seed','fold','error'])
    summary=[];by_class=[];by_round=[]
    for budget in budgets:
        for method in METHODS:
            cases=[r for r in all_verify if r['budget']==budget and r['method']==method and r['reproduced']]
            ev=[r for r in all_events if r['budget']==budget and r['method']==method]
            correct=sum(r['correct'] for r in ev)
            summary.append({'budget':budget,'method':method,'verified_cases':len(cases),
                            'accepted_total':len(ev),'correct_total':correct,
                            'precision_accepted':correct/len(ev) if ev else '',
                            'mean_accepted_per_case':len(ev)/len(cases) if cases else ''})
            for cls in range(5):
                ee=[r for r in ev if r['pseudo_class']==cls]
                by_class.append({'budget':budget,'method':method,'pseudo_class':cls,
                                 'n_accepted':len(ee),'n_correct':sum(r['correct'] for r in ee),
                                 'precision':sum(r['correct'] for r in ee)/len(ee) if ee else ''})
            for it in range(1,5):
                ee=[r for r in ev if r['iteration']==it]
                rr=[r for r in all_rounds if r['budget']==budget and r['method']==method and r['iteration']==it]
                by_round.append({'budget':budget,'method':method,'iteration':it,
                                 'rounds_executed':len(rr),'candidates_total':sum(r['candidates'] for r in rr),
                                 'accepted':len(ee),'correct':sum(r['correct'] for r in ee),
                                 'precision':sum(r['correct'] for r in ee)/len(ee) if ee else ''})
    csv_write(OUT/'22_resumen.csv',summary,
              ['budget','method','verified_cases','accepted_total','correct_total','precision_accepted','mean_accepted_per_case'])
    csv_write(OUT/'22_por_clase.csv',by_class,
              ['budget','method','pseudo_class','n_accepted','n_correct','precision'])
    csv_write(OUT/'22_por_iteracion.csv',by_round,
              ['budget','method','iteration','rounds_executed','candidates_total','accepted','correct','precision'])
    expected=len(budgets)*len(seeds)*len(selected_folds)*len(METHODS)
    manifest={'status':'COMPLETO' if not errors and len(all_verify)==expected else 'PARCIAL',
              'verified_cases':len(all_verify),'expected_cases':expected,
              'errors':errors,'source_script15_sha256':digest(SCRIPTS/'15_robustez_multisemilla.py'),
              'source_script16_sha256':digest(SCRIPTS/'16_comparacion_ssl_equitativa.py'),
              'notes':['Pseudo-labels were reconstructed; they were not stored in the original NPZ files',
                       'U ground truth is accessed only for post-decision auditing',
                       'Each acceptance represents one acquisition, not 32 independent observations',
                       'Acceptance frequencies are not comparable with test-set denominators',
                       'Seeds and folds share original acquisitions; results are descriptive']}
    (OUT/'22_manifiesto.json').write_text(json.dumps(manifest,indent=2,ensure_ascii=False),encoding='utf-8')
    print('\nRESULTADOS AUDITORIA PSEUDOETIQUETAS')
    print('Estado:',manifest['status'],'| Reproducciones:',len(all_verify),'/',expected)
    for item in summary:
        if item['verified_cases']:
            p=item['precision_accepted']
            print(f"L={item['budget']:02d} {item['method']:<18} "
                  f"aceptadas={item['accepted_total']} "
                  f"correctas={item['correct_total']} "
                  f"precision={'no accepted samples' if p=='' else f'{p:.3f}'}")
    print('Output:',OUT)
    if errors:
        print('WARNING: discrepancies found; see 22_errores.csv. Do not use partial results in the manuscript.')

if __name__=='__main__':
    main()
