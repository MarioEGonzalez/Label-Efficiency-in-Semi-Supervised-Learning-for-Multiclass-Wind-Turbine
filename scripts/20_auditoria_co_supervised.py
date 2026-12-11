"""Audit the agreement between Co-Supervised and SVM-RBF."""


import argparse, csv, hashlib, importlib.util, json, ast
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
D15 = ROOT/'08_robustez_multisemilla'
D16 = ROOT/'09_ssl_comparacion_equitativa'
SCRIPTS = ROOT/'scripts'
OUT = ROOT/'14_auditoria_co_supervised'
SEEDS = (11,22,33,44,55)
BUDGETS = (12,16,20)
FOLDS = (1,2,3,4,5)

def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''): h.update(chunk)
    return h.hexdigest()

def need(ok,msg):
    if not ok: raise RuntimeError(msg)

def load(path):
    need(path.is_file(),f'Missing file: {path}')
    with np.load(path,allow_pickle=False) as a:
        return {k:a[k].copy() for k in a.files}

def jload(path):
    need(path.is_file(),f'Missing report: {path}')
    return json.loads(path.read_text(encoding='utf-8'))

def write_csv(path,rows):
    if not rows: return
    cols=list(dict.fromkeys(k for r in rows for k in r))
    with path.open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=cols);w.writeheader();w.writerows(rows)

def import_from(path,name):
    spec=importlib.util.spec_from_file_location(name,path)
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    return mod

def audit_files():
    rowlist=[]; discrepancies=[]; summary=[]
    for B in BUDGETS:
        ag=wg=0; ng=nw=0
        confs={}; selections={'svm_rbf':{},'co_supervised':{}}
        for seed in SEEDS:
            for fold in FOLDS:
                a_dir=D15/f'seed_{seed:03d}'/f'fold_{fold:02d}'/f'L_{B:02d}'
                b_dir=D16/f'seed_{seed:03d}'/f'fold_{fold:02d}'/f'L_{B:02d}'
                a_path=a_dir/'FINAL_svm_rbf.npz'
                b_path=b_dir/'co_supervised.npz'
                a=load(a_path);b=load(b_path)
                ar=jload(a_dir/'FINAL_svm_rbf.json')
                br=jload(b_dir/'co_supervised.json')
                for rep,p in ((ar,a_path),(br,b_path)):
                    need(rep['pred_sha256']==sha(p),f'Hash distinto: {p}')
                    sig=rep['signature']
                    need((int(sig['budget']),int(sig['fold']),int(sig['seed']))==(B,fold,seed),f'Firma incompatible: {p}')
                for name in ('ids','truth','test_window_idx','window_true'):
                    need(np.array_equal(a[name],b[name]),f'{name} difiere, seed={seed} fold={fold} L={B}')
                ids=np.asarray(a['ids'],dtype=int)
                truth=np.asarray(a['truth'],dtype=int)
                yp_a=np.asarray(a['pred'],dtype=int)
                yp_b=np.asarray(b['pred'],dtype=int)
                wp_a=np.asarray(a['window_pred'],dtype=int)
                wp_b=np.asarray(b['window_pred'],dtype=int)
                need(len(ids)==len(truth)==len(yp_a)==len(yp_b)==13,'Expected 13 acquisitions per fold')
                need(len(wp_a)==len(wp_b)==416,'Expected 416 windows per fold')
                ng+=len(ids);nw+=len(wp_a)
                ag+=int(np.sum(yp_a==yp_b));wg+=int(np.sum(wp_a==wp_b))
                same_acq=bool(np.array_equal(yp_a,yp_b))
                same_win=bool(np.array_equal(wp_a,wp_b))
                sig_a=ar['signature'];sig_b=br['signature']
                same_labels=sorted(sig_a.get('labeled_ids',[]))==sorted(sig_b.get('labeled_ids',[]))
                need(same_labels,f'Subconjuntos L distintos seed={seed} fold={fold} B={B}')
                
                cfg_a=ar['selected_config']; cfg_b=br['selected_config']
                selections['svm_rbf'][str(cfg_a)]=selections['svm_rbf'].get(str(cfg_a),0)+1
                selections['co_supervised'][str(cfg_b)]=selections['co_supervised'].get(str(cfg_b),0)+1
                for i,gid in enumerate(ids):
                    rowlist.append({'budget':B,'seed':seed,'fold':fold,'acquisition_id':int(gid),
                                    'truth':int(truth[i]),'svm_rbf_pred':int(yp_a[i]),
                                    'co_supervised_pred':int(yp_b[i]),
                                    'same_prediction':int(yp_a[i]==yp_b[i]),
                                    'svm_rbf_correct':int(yp_a[i]==truth[i]),
                                    'co_supervised_correct':int(yp_b[i]==truth[i])})
                if not same_acq or not same_win:
                    discrepancies.append({'budget':B,'seed':seed,'fold':fold,
                                          'same_acquisition_predictions':same_acq,
                                          'same_window_predictions':same_win,
                                          'different_acquisitions':int(np.sum(yp_a!=yp_b)),
                                          'different_windows':int(np.sum(wp_a!=wp_b)),
                                          'svm_config':json.dumps(cfg_a),'co_config':json.dumps(cfg_b)})
                confs[(seed,fold)]=(same_acq,same_win)
        summary.append({'budget':B,'acquisition_agreement':ag/ng,'acquisition_equal':ag,
                        'acquisition_total':ng,'window_agreement':wg/nw,'window_equal':wg,
                        'window_total':nw,'different_folds_acquisition':sum(not x[0] for x in confs.values()),
                        'different_folds_window':sum(not x[1] for x in confs.values()),
                        'svm_selected_configs':json.dumps(selections['svm_rbf'],ensure_ascii=False),
                        'co_selected_configs':json.dumps(selections['co_supervised'],ensure_ascii=False)})
    return rowlist,discrepancies,summary

def code_check():
    p=SCRIPTS/'16_comparacion_ssl_equitativa.py'
    source=p.read_text(encoding='utf-8-sig')
    tree=ast.parse(source)
    fn={n.name:n for n in tree.body if isinstance(n,(ast.FunctionDef,ast.AsyncFunctionDef))}
    need('fit_committee' in fn and 'predict_average' in fn,'Expected functions were not found in script 16')
    body=ast.get_source_segment(source,fn['fit_committee'])
    avg=ast.get_source_segment(source,fn['predict_average'])
    return {'script16_sha256':sha(p), 'script15_sha256':sha(SCRIPTS/'15_robustez_multisemilla.py'),
            'vistas_pares_impares_definidas':all(t in body for t in ('np.arange(0,X.shape[1],2)','np.arange(1,X.shape[1],2)')),
            'promedio_probabilidades_definido':'np.mean(' in avg,
            'limitacion':'Static inspection does not establish execution or model independence'}

def refit_one(seed,fold,budget):
    """Reconstruct probabilities without changing saved results."""
    p15=SCRIPTS/'15_robustez_multisemilla.py'
    p16=SCRIPTS/'16_comparacion_ssl_equitativa.py'
    base=import_from(p15,'ieee_auditoria_base15')
    committee=import_from(p16,'ieee_auditoria_base16')
    X,y,g,*_=base.load_data()
    d15=D15/f'seed_{seed:03d}'/f'fold_{fold:02d}'/f'L_{budget:02d}'
    d16=D16/f'seed_{seed:03d}'/f'fold_{fold:02d}'/f'L_{budget:02d}'
    pre=load(d15/'preprocessing.npz')
    Xp=((X[:,pre['idx']].astype(np.float64)-pre['mu'])/pre['scale']).astype(np.float32)
    L=np.asarray(pre['labeled_idx'],dtype=int)
    ra=jload(d15/'FINAL_svm_rbf.json')
    rb=jload(d16/'co_supervised.json')
    a=load(d15/'FINAL_svm_rbf.npz')
    b=load(d16/'co_supervised.npz')
    T=np.asarray(a['test_window_idx'],dtype=int)
    need(np.array_equal(T,b['test_window_idx']),'Test distinto entre controles')
    unlabeled_ids=rb['signature']['unlabeled_ids']
    U=np.flatnonzero(np.isin(g,unlabeled_ids))
    need(len(L)==budget*32 and len(U)==(39-budget)*32,'Presupuesto de indices inconsistente')
    need(not set(g[T]).intersection(g[L]) and not set(g[T]).intersection(g[U]),'Acquisition leakage')
    def chosen(trials,selected):
        candidates=[r for r in trials if r.get('config')==selected and 'validation' in r]
        need(candidates,'Selected trial not found')
        return max(candidates,key=lambda r:(r['validation']['macro_f1'],r['validation']['accuracy'],-r.get('id',r.get('config_id',0))))
    sa=chosen(ra['validation_trials'],ra['selected_config'])
    sb=chosen(rb['trials'],rb['selected_config'])
    
    predictor_a=base.fit_predictor('svm_rbf',ra['selected_config'],Xp,L,U,y,g,int(sa['seed']))
    predictor_b,_=committee.fit_committee('co_supervised',rb['selected_config'],Xp,y,g,L,U,int(sb['seed']))
    pa=predictor_a(Xp[T]);pb=predictor_b(Xp[T])
    _,yta,ya=base.aggregate(y[T],g[T],pa)
    _,ytb,yb=base.aggregate(y[T],g[T],pb)
    need(np.array_equal(yta,ytb),'Verdad diferente')
    result={'seed':seed,'fold':fold,'budget':budget,
            'svm_reproduces_window_pred':bool(np.array_equal(pa.argmax(1),a['window_pred'])),
            'co_reproduces_window_pred':bool(np.array_equal(pb.argmax(1),b['window_pred'])),
            'svm_reproduces_acquisition_pred':bool(np.array_equal(ya,a['pred'])),
            'co_reproduces_acquisition_pred':bool(np.array_equal(yb,b['pred'])),
            'equal_acquisition_decisions_after_refit':bool(np.array_equal(ya,yb)),
            'equal_window_decisions_after_refit':bool(np.array_equal(pa.argmax(1),pb.argmax(1))),
            'probability_MAE_window':float(np.abs(pa-pb).mean()),
            'probability_max_absolute_difference_window':float(np.abs(pa-pb).max()),
            'note':'The reconstructed probabilities were not stored in the original NPZ files; this is an additional check.'}
    return result

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--refit-one',action='store_true',help='Refit one fold to compare predicted probabilities')
    ap.add_argument('--seed',type=int,default=44,choices=SEEDS)
    ap.add_argument('--fold',type=int,default=1,choices=FOLDS)
    ap.add_argument('--budget',type=int,default=12,choices=BUDGETS)
    args=ap.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    rows,dif,summary=audit_files()
    checks=code_check()
    write_csv(OUT/'20_predicciones_adquisicion.csv',rows)
    write_csv(OUT/'20_discrepancias.csv',dif)
    write_csv(OUT/'20_resumen_coincidencias.csv',summary)
    result={'estado':'AUDITORIA_DE_RESULTADOS_COMPLETADA','inspeccion_codigo':checks,
            'resumen':summary,'discrepancias':len(dif),
            'advertencias':['Identical class predictions do not imply identical probabilities',
                            'Full agreement requires reproducing at least one case with probabilities',
                            'The original 675 evaluations were not retrained']}
    if args.refit_one:
        result['refit_one']=refit_one(args.seed,args.fold,args.budget)
        print('REPRODUCCION DE UN FOLD:',json.dumps(result['refit_one'],indent=2))
    (OUT/'20_informe.json').write_text(json.dumps(result,indent=2,ensure_ascii=False),encoding='utf-8')
    print('\nAUDITORIA SVM-RBF vs CO-SUPERVISED')
    for row in summary:
        print('L={budget}: acquisitions={acquisition_equal}/{acquisition_total} ({acquisition_agreement:.1%}); windows={window_equal}/{window_total} ({window_agreement:.1%})'.format(**row))
    print('Output:',OUT)
    if not args.refit_one:
        print('To verify probabilities, run with --refit-one --seed 44 --fold 1 --budget 12')

if __name__=='__main__': main()
