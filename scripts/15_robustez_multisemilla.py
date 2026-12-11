"""Run the primary five-seed, five-fold evaluation."""


import os
for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_var, "4")
import argparse
import csv
import hashlib
import json
import platform
import sys
import time
import traceback
import warnings
from pathlib import Path

import numpy as np
import sklearn
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.feature_selection import f_classif
from sklearn.metrics import accuracy_score, f1_score, balanced_accuracy_score, pairwise_distances
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.semi_supervised import LabelSpreading
from sklearn.svm import SVC

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "03_representaciones/01_welch_psd/03_welch_psd_2080.npz"
OUT = ROOT / "08_robustez_multisemilla"
ORIGINAL = ROOT / "06_eficiencia_etiquetas" / "auditoria.json"
SCRIPT_VERSION = "15_v1_20261117"
SEEDS = (11, 22, 33, 44, 55)
BUDGETS = (12, 16, 20)
QUOTAS = {12:(8,1,1,1,1), 16:(11,2,1,1,1), 20:(12,2,2,2,2)}
METHODS = ("svm_rbf", "svm_self_training", "extratrees", "label_spreading")
GRIDS = {
    "svm_rbf": ({"C":1.0}, {"C":10.0}),
    "svm_self_training": ({"C":1.0,"threshold":0.85}, {"C":10.0,"threshold":0.95}),
    "extratrees": ({"min_samples_leaf":1}, {"min_samples_leaf":2}),
    "label_spreading": ({"gamma_factor":0.5,"alpha":0.2}, {"gamma_factor":2.0,"alpha":0.2}),
}
N_CLASSES = 5


def require(ok, msg):
    if not bool(ok):
        raise RuntimeError(msg)


def sha256(path):
    h=hashlib.sha256()
    with open(path,"rb") as f:
        for block in iter(lambda:f.read(4*1024*1024),b""):
            h.update(block)
    return h.hexdigest()


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp=path.with_suffix(".json.tmp")
    with open(tmp,"w",encoding="utf-8") as f:
        json.dump(data,f,indent=2,ensure_ascii=False,allow_nan=False)
    os.replace(tmp,path)


def write_npz(path, **data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp=path.with_suffix(".npz.tmp")
    with open(tmp,"wb") as f:
        np.savez_compressed(f,**data)
    os.replace(tmp,path)


def write_csv(path, rows):
    if not rows: return
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp=path.with_suffix(".csv.tmp")
    with open(tmp,"w",newline="",encoding="utf-8-sig") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    os.replace(tmp,path)


def load_data():
    require(SOURCE.is_file(),f"Missing {SOURCE}")
    with np.load(SOURCE,allow_pickle=False) as f:
        X=f["X_welch"].astype(np.float32)
        y=f["y_windows"].astype(np.int8)
        groups=f["group_ids"].astype(np.int32)
        wid=f["window_id"]
    require(X.shape==(2080,6168),f"Welch invalido {X.shape}")
    require(y.shape==groups.shape==(2080,),"Metadatos incompatibles")
    require(np.array_equal(wid,np.arange(2080)),"Incompatible window order")
    require(np.isfinite(X).all(),"Non-finite features")
    ids=np.unique(groups)
    require(len(ids)==65,"Incorrect group count")
    label={}
    for gid in ids:
        idx=groups==gid
        require(idx.sum()==32 and np.unique(y[idx]).size==1,"Grupo invalido")
        label[int(gid)]=int(y[idx][0])
    exp_y=np.array([label[int(g)] for g in ids])
    require(np.array_equal(np.bincount(exp_y,minlength=5),[45,5,5,5,5]),"Invalid class counts")
    return X,y,groups,ids,exp_y,label


def folds(ids, exp_y):
    
    outer=StratifiedKFold(n_splits=5,shuffle=True,random_state=20261109)
    for fold,(outer_pos,test_pos) in enumerate(outer.split(ids,exp_y),1):
        otr=ids[outer_pos]; test=ids[test_pos]
        lk=dict(zip(map(int,ids),map(int,exp_y)))
        inner=StratifiedKFold(n_splits=4,shuffle=True,random_state=20261109+fold)
        it,iv=next(inner.split(otr,np.array([lk[int(g)] for g in otr])))
        train,val=otr[it],otr[iv]
        require(len(train)==39 and len(val)==13 and len(test)==13,"Split invalido")
        require(not(set(train)&set(val) or set(train)&set(test) or set(val)&set(test)),"Fuga")
        for g,expected in ((train,[27,3,3,3,3]),(val,[9,1,1,1,1]),(test,[9,1,1,1,1])):
            require(np.array_equal(np.bincount([lk[int(v)] for v in g],minlength=5),expected),"Cuotas fold invalidas")
        yield fold,train,val,test


def nested(train, lookup, seed, fold):
    rng=np.random.default_rng(100000*seed+fold)
    pools={c:rng.permutation([int(v) for v in train if lookup[int(v)]==c]) for c in range(5)}
    result={}
    for budget,quotas in QUOTAS.items():
        L=np.sort(np.concatenate([pools[c][:quotas[c]] for c in range(5)]))
        U=np.sort(np.setdiff1d(train,L))
        require(len(L)==budget and len(U)==39-budget,"Presupuesto invalido")
        result[budget]=(L,U)
    require(set(result[12][0])<set(result[16][0])<set(result[20][0]),"No anidados")
    return result


def aggregate(y,groups,p):
    ids=np.unique(groups); yt=[];yp=[]
    require(p.shape==(len(y),5) and np.isfinite(p).all(),"Probabilidades invalidas")
    for gid in ids:
        mask=(groups==gid)
        require(mask.sum()==32 and len(np.unique(y[mask]))==1,"Grupo val/test invalido")
        yt.append(int(y[mask][0]))
        yp.append(int(p[mask].mean(axis=0).argmax()))
    return ids,np.array(yt,dtype=int),np.array(yp,dtype=int)


def measures(yt,yp):
    return {"macro_f1":float(f1_score(yt,yp,labels=range(5),average="macro",zero_division=0)),
            "accuracy":float(accuracy_score(yt,yp)),
            "balanced_accuracy":float(balanced_accuracy_score(yt,yp))}


def aligned(model,X):
    raw=model.predict_proba(X)
    p=np.zeros((len(X),5),dtype=float)
    p[:,np.asarray(model.classes_,dtype=int)]=raw
    require(np.isfinite(p).all(),"Non-finite probabilities")
    return p


def svm(cfg,seed):
    return SVC(C=cfg["C"],kernel="rbf",gamma="scale",class_weight="balanced",
               probability=True,random_state=seed,cache_size=512)


def fit_predictor(method,cfg,X,L,U,y,groups,seed):
    XL=X[L]; yL=y[L]; XU=X[U]; gU=groups[U]
    require(set(np.unique(yL))==set(range(5)),"Not all classes are present")
    if method=="svm_rbf":
        model=svm(cfg,seed).fit(XL,yL)
        return lambda A:aligned(model,A)
    if method=="extratrees":
        model=ExtraTreesClassifier(n_estimators=300,min_samples_leaf=cfg["min_samples_leaf"],
                                  class_weight="balanced",random_state=seed,n_jobs=4).fit(XL,yL)
        return lambda A:aligned(model,A)
    if method=="svm_self_training":
        tx=XL.copy();ty=yL.copy(); remaining=np.ones(len(U),dtype=bool)
        for rnd in range(4):
            model=svm(cfg,seed+rnd).fit(tx,ty)
            idx=np.flatnonzero(remaining)
            if len(idx)==0: break
            p=aligned(model,XU[idx]); selected={}
            for gid in np.unique(gU[idx]):
                avg=p[gU[idx]==gid].mean(axis=0)
                cl=int(avg.argmax())
                if avg[cl]>=cfg["threshold"]: selected[int(gid)]=cl
            if not selected:break
            choose=idx[np.isin(gU[idx],list(selected))]
            tx=np.concatenate((tx,XU[choose]))
            ty=np.concatenate((ty,np.array([selected[int(g)] for g in gU[choose]],dtype=np.int8)))
            remaining[choose]=False
        model=svm(cfg,seed+10).fit(tx,ty)
        return lambda A:aligned(model,A)
    if method=="label_spreading":
        all_x=np.concatenate((XL,XU))
        rng=np.random.default_rng(seed)
        subset=all_x[rng.choice(len(all_x),size=min(256,len(all_x)),replace=False)]
        D=pairwise_distances(subset,metric="sqeuclidean",n_jobs=1)
        positive=D[np.triu_indices(len(D),k=1)]
        positive=positive[np.isfinite(positive)&(positive>0)]
        require(len(positive)>0,"Distancias degeneradas")
        gamma=cfg["gamma_factor"]/float(np.median(positive))
        
        model=LabelSpreading(kernel="rbf",gamma=gamma,alpha=cfg["alpha"],
                             max_iter=100,tol=1e-4,n_jobs=4)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore",category=UserWarning)
            model.fit(all_x,np.concatenate((yL,np.full(len(U),-1,dtype=np.int8))))
        require(np.isfinite(model.label_distributions_).all(),"LabelSpreading no finito")
        return lambda A:aligned(model,A)
    raise ValueError(method)


def preprocess(X,y,groups,L,seed,fold,budget,folder,source_hash):
    path=folder/"preprocessing.npz"; meta=folder/"preprocessing.json"
    signature={"version":SCRIPT_VERSION,"source_sha256":source_hash,"seed":seed,"fold":fold,
               "budget":budget,"labeled_ids":sorted(map(int,np.unique(groups[L]))),"K":1024}
    if path.exists() or meta.exists():
        require(path.exists() and meta.exists(),"Partial preprocessing")
        saved=json.loads(meta.read_text(encoding="utf-8"))
        require(saved["signature"]==signature and saved["sha256"]==sha256(path),"Preprocesamiento incompatible")
        with np.load(path,allow_pickle=False) as a:
            idx=a["idx"];mu=a["mu"];scale=a["scale"]
    else:
        start=time.perf_counter()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore",category=RuntimeWarning)
            scores,_=f_classif(X[L].astype(np.float64),y[L])
        scores=np.nan_to_num(scores,nan=0.0,posinf=np.finfo(np.float64).max,neginf=0.0)
        order=np.lexsort((np.arange(X.shape[1]),-np.maximum(scores,0.0)))
        idx=order[:1024].astype(np.int32)
        
        scaler=StandardScaler().fit(X[L][:,idx].astype(np.float64))
        mu=scaler.mean_;scale=scaler.scale_
        write_npz(path,idx=idx,mu=mu,scale=scale,labeled_idx=L)
        write_json(meta,{"signature":signature,"sha256":sha256(path),"seconds":round(time.perf_counter()-start,3)})
    require(idx.shape==mu.shape==scale.shape==(1024,) and np.all(scale>0),"Preprocesamiento invalido")
    xx=((X[:,idx].astype(np.float64)-mu)/scale).astype(np.float32)
    require(np.isfinite(xx).all(),"Escalado invalido")
    return xx


def run_model(method,cfgs,xx,y,g,L,U,V,T,seed,fold,budget,folder,source_hash):
    pred_path=folder/f"FINAL_{method}.npz"; rep_path=folder/f"FINAL_{method}.json"
    signature={"version":SCRIPT_VERSION,"source_sha256":source_hash,"fold":fold,
               "budget":budget,"seed":seed,"method":method,
               "labeled_ids":sorted(map(int,np.unique(g[L])))}
    if pred_path.exists() or rep_path.exists():
        require(pred_path.exists() and rep_path.exists(),f"Partial output: {method}")
        report=json.loads(rep_path.read_text(encoding="utf-8"))
        require(report["signature"]==signature and report["pred_sha256"]==sha256(pred_path),
                f"Incompatible output: {rep_path}")
        return report
    trials=[]
    for i,cfg in enumerate(cfgs):
        t0=time.perf_counter(); model_seed=int(seed*10000+fold*100+budget+i)
        try:
            predictor=fit_predictor(method,cfg,xx,L,U,y,g,model_seed)
            _,yt,yp=aggregate(y[V],g[V],predictor(xx[V]))
            trials.append({"config":cfg,"config_id":i,"validation":measures(yt,yp),
                           "seconds":round(time.perf_counter()-t0,3),"seed":model_seed})
        except Exception as e:
            trials.append({"config":cfg,"config_id":i,"error":str(e),"seconds":round(time.perf_counter()-t0,3)})
    write_json(folder/f"VALID_{method}.json",{"signature":signature,"trials":trials})
    valid=[v for v in trials if "validation" in v]
    require(valid,f"No valid configurations for {method}, fold {fold}, seed {seed}, L={budget}")
    best=max(valid,key=lambda v:(v["validation"]["macro_f1"],v["validation"]["accuracy"],-v["config_id"]))
    t0=time.perf_counter();predictor=fit_predictor(method,best["config"],xx,L,U,y,g,best["seed"])
    probs=predictor(xx[T]);ids,yt,yp=aggregate(y[T],g[T],probs)
    report={"status":"completed","signature":signature,"selected_config":best["config"],
            "validation":best["validation"],"test":measures(yt,yp),
            "seconds_test_fit":round(time.perf_counter()-t0,3),
            "validation_trials":trials,
            "test_group_count":len(ids)}
    write_npz(pred_path,ids=ids,truth=yt,pred=yp,test_window_idx=T,
              window_pred=probs.argmax(axis=1),window_true=y[T])
    report["pred_sha256"]=sha256(pred_path)
    write_json(rep_path,report)
    return report


def collect():
    raw=[];oof=[];pair=[]
    for seed in SEEDS:
        for budget in BUDGETS:
            for method in METHODS:
                predictions={};fold_scores=[]
                for fold in range(1,6):
                    folder=OUT/f"seed_{seed:03d}"/f"fold_{fold:02d}"/f"L_{budget:02d}"
                    p=folder/f"FINAL_{method}.npz";j=folder/f"FINAL_{method}.json"
                    if not(p.exists() and j.exists()):continue
                    r=json.loads(j.read_text(encoding="utf-8"))
                    with np.load(p,allow_pickle=False) as a:
                        for gid,yt,yp in zip(a["ids"],a["truth"],a["pred"]):
                            require(int(gid) not in predictions,"Test repetido")
                            predictions[int(gid)]=(int(yt),int(yp))
                    fold_scores.append(r["test"]["macro_f1"])
                    raw.append({"seed":seed,"budget":budget,"fold":fold,"method":method,
                                "test_macro_f1":r["test"]["macro_f1"],
                                "test_accuracy":r["test"]["accuracy"],
                                "validation_macro_f1":r["validation"]["macro_f1"],
                                "seconds_test_fit":r["seconds_test_fit"]})
                if len(predictions)==65:
                    truth,pred=zip(*(predictions[k] for k in sorted(predictions)))
                    score=measures(np.array(truth),np.array(pred))
                    oof.append({"seed":seed,"budget":budget,"method":method,
                                "oof_macro_f1":score["macro_f1"],"oof_accuracy":score["accuracy"],
                                "fold_mean_macro_f1":float(np.mean(fold_scores)),
                                "fold_sd_macro_f1":float(np.std(fold_scores,ddof=1))})
    lookup={(r["seed"],r["budget"],r["method"]):r for r in oof}
    for seed in SEEDS:
        for budget in BUDGETS:
            for method,baseline in (("svm_self_training","svm_rbf"),("label_spreading","extratrees")):
                a=lookup.get((seed,budget,method));b=lookup.get((seed,budget,baseline))
                if a and b:
                    pair.append({"seed":seed,"budget":budget,"method":method,"baseline":baseline,
                                 "delta_oof_macro_f1":a["oof_macro_f1"]-b["oof_macro_f1"]})
    write_csv(OUT/"resultados_por_fold.csv",raw)
    write_csv(OUT/"resumen_por_semilla.csv",oof)
    write_csv(OUT/"diferencias_pareadas_por_semilla.csv",pair)
    summary=[]
    for budget in BUDGETS:
        for method in METHODS:
            arr=np.array([r["oof_macro_f1"] for r in oof if r["budget"]==budget and r["method"]==method])
            if len(arr):
                summary.append({"budget":budget,"method":method,"n_seeds_completed":len(arr),
                    "oof_macro_f1_mean":float(arr.mean()),
                    "oof_macro_f1_sd":float(arr.std(ddof=1)) if len(arr)>1 else 0.0,
                    "min":float(arr.min()),"max":float(arr.max())})
    write_csv(OUT/"resumen_robustez.csv",summary)
    return len(raw),len(oof)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--audit-only",action="store_true")
    parser.add_argument("--max-jobs",type=int,default=0,help="Maximum number of new final models (0=all)")
    args=parser.parse_args()
    require(args.max_jobs>=0,"max-jobs invalido")
    begin=time.perf_counter()
    X,y,g,ids,exp_y,lookup=load_data()
    source_hash=sha256(SOURCE)
    if ORIGINAL.is_file():
        orig=json.loads(ORIGINAL.read_text(encoding="utf-8"))
        require(orig["source_sha256"]==source_hash,"Input source differs from script 13")
    outer=list(folds(ids,exp_y))
    OUT.mkdir(parents=True,exist_ok=True)
    assignments=[]
    for seed in SEEDS:
        for fold,train,val,test in outer:
            budgets=nested(train,lookup,seed,fold)
            for budget,(L,U) in budgets.items():
                for role,gg in (("labeled",L),("unlabeled",U),("validation",val),("test",test)):
                    for gid in gg:
                        assignments.append({"seed":seed,"fold":fold,"budget":budget,
                                            "role":role,"experiment_id":int(gid),
                                            "class_id":lookup[int(gid)]})
    write_csv(OUT/"asignaciones_multisemilla.csv",assignments)
    write_json(OUT/"auditoria.json",{"source_sha256":source_hash,"script_version":SCRIPT_VERSION,
        "seeds":SEEDS,"folds":5,"budgets":BUDGETS,"quotas":QUOTAS,"methods":METHODS,
        "window_count":2080,"experiment_count":65,"top_k":1024,
        "notes":["External tests fixed across seeds; these are not independent cohorts",
                 "Validation: 13 extra labels per fold, excluded from training-label budget",
                 "U labels are only used for stratified sampling and are not supplied to models",
                 "Label Spreading RBF: nueva variante, NO comparable como replica de kNN historico",
                 "No hyperparameter tuning or preprocessing fitting on test data"]})
    print("AUDIT OK | 5 folds | 5 seeds | 3 budgets | 4 modelos",flush=True)
    if args.audit_only:
        print(f"Tiempo: {time.perf_counter()-begin:.2f} s");return
    new=0
    try:
        for seed in SEEDS:
            for fold,train,val,test in outer:
                budgets=nested(train,lookup,seed,fold)
                for budget,(lab,unlab) in budgets.items():
                    folder=OUT/f"seed_{seed:03d}"/f"fold_{fold:02d}"/f"L_{budget:02d}"
                    folder.mkdir(parents=True,exist_ok=True)
                    L,U,V,T=[np.flatnonzero(np.isin(g,gg)) for gg in (lab,unlab,val,test)]
                    require([len(v) for v in (L,U,V,T)]==[budget*32,(39-budget)*32,416,416],"Indices invalidos")
                    existing=sum((folder/f"FINAL_{m}.json").exists() for m in METHODS)
                    if args.max_jobs and new>=args.max_jobs and existing<len(METHODS):
                        print("Limite max-jobs alcanzado; ejecutar nuevamente para continuar")
                        return
                    xx=preprocess(X,y,g,L,seed,fold,budget,folder,source_hash)
                    for method in METHODS:
                        already=(folder/f"FINAL_{method}.json").exists()
                        if args.max_jobs and new>=args.max_jobs and not already:
                            print("Limite max-jobs alcanzado; ejecutar nuevamente para continuar")
                            return
                        t0=time.perf_counter()
                        try:
                            r=run_model(method,GRIDS[method],xx,y,g,L,U,V,T,seed,fold,budget,folder,source_hash)
                        except Exception as exc:
                            write_json(folder/f"ERROR_{method}.json",{"error":str(exc),"traceback":traceback.format_exc()})
                            print(f"[ERROR] seed={seed} fold={fold} L={budget} {method}: {exc}",flush=True)
                            continue
                        if not already:new+=1
                        print(f"seed={seed:02d} fold={fold} L={budget:02d} | {method:18s} | "
                              f"F1={r['test']['macro_f1']:.4f} | {time.perf_counter()-t0:.1f}s",flush=True)
                    del xx
    finally:
        nr,no=collect()
        write_json(OUT/"estado_ejecucion.json",{"script_version":SCRIPT_VERSION,"source_sha256":source_hash,
            "completed_fold_models":nr,"complete_seed_budget_method_oof":no,
            "expected_fold_models":len(SEEDS)*5*len(BUDGETS)*len(METHODS),
            "elapsed_current_execution_seconds":round(time.perf_counter()-begin,3),
            "python":sys.version.split()[0],"sklearn":sklearn.__version__,
            "platform":platform.platform(),"gpu_used":False})
        print(f"RESUMEN: {nr}/{len(SEEDS)*5*len(BUDGETS)*len(METHODS)} modelos finales, "
              f"{no} OOF completos | tiempo ejecucion {time.perf_counter()-begin:.1f}s",flush=True)

if __name__=="__main__":
    main()
