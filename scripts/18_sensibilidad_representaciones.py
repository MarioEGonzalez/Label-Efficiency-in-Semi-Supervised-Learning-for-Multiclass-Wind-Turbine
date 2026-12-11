"""Compare FFT, STFT, and Welch feature representations."""


import os
for _e in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_e, "4")
import argparse, csv, hashlib, importlib.util, json, platform, sys, time, traceback
from pathlib import Path
import numpy as np
from scipy.signal import stft
import sklearn

ROOT = Path(__file__).resolve().parents[1]
OLD_ROOT = Path(__file__).resolve().parents[1]
SCRIPT15 = ROOT / "scripts" / "15_robustez_multisemilla.py"
REF_DIR = ROOT / "08_robustez_multisemilla"
OUT = ROOT / "12_sensibilidad_representaciones"
REP_DIR = OUT / "representaciones"
VERSION = "18_v1_20261117_fft_stft_svm"
REPS = ("fft", "stft")
METHODS = ("svm_rbf", "svm_self_training")
EXPECTED = len(REPS) * len(METHODS) * 3 * 5 * 5
BATCH = 8


def require(condition, message):
    if not bool(condition):
        raise RuntimeError(message)


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for blk in iter(lambda: f.read(4 * 1024 * 1024), b''):
            h.update(blk)
    return h.hexdigest()


def json_save(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    with open(tmp, 'w', encoding='utf-8') as f:
        json.dump(obj, f, indent=2, ensure_ascii=False, allow_nan=False)
    os.replace(tmp, path)


def csv_save(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    tmp = path.with_name(path.name + '.tmp')
    with open(tmp, 'w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    os.replace(tmp, path)


def load_15():
    require(SCRIPT15.is_file(), f'Script 15 not found: {SCRIPT15}')
    spec = importlib.util.spec_from_file_location('ieee_script15_reference', SCRIPT15)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    require(mod.SEEDS == (11, 22, 33, 44, 55), 'The seeds in script 15 have changed')
    require(mod.BUDGETS == (12, 16, 20), 'The budgets in script 15 have changed')
    require(mod.QUOTAS == {12:(8,1,1,1,1), 16:(11,2,1,1,1), 20:(12,2,2,2,2)}, 'Cuotas del 15 cambiaron')
    require(mod.METHODS[:2] == METHODS, 'The first two models in script 15 have changed')
    require(mod.SOURCE.is_file(), 'Welch input for script 15 is missing')
    require(REF_DIR.is_dir(), 'The 08_robustez_multisemilla directory is missing')
    return mod


def find_windows():
    possible = [ROOT / '02_ventanas' / '02_dataset_ventanas_2080.npz',
                OLD_ROOT / '02_ventanas' / '02_dataset_ventanas_2080.npz']
    for p in possible:
        if p.is_file():
            return p
    raise FileNotFoundError('02_dataset_ventanas_2080.npz was not found in the expected directories. '\
                            'Copialo a ROOT/02_ventanas o modifica find_windows().')


def window_source_metadata(path, yref, gref):
    with np.load(path, allow_pickle=False) as a:
        require({'X_windows','y_windows','group_ids','window_id','fs_hz'}.issubset(a.files),
                'Window NPZ: missing columns')
        xshape = a['X_windows'].shape
        require(xshape == (2080, 3200, 24), f'Unexpected window shape: {xshape}')
        require(np.array_equal(a['y_windows'], yref), 'Labels do not match Welch exactly')
        require(np.array_equal(a['group_ids'], gref), 'Acquisition IDs do not match Welch')
        require(np.array_equal(a['window_id'], np.arange(2080)), 'Window ordering differs')
        fs = float(a['fs_hz'])
        require(np.isfinite(fs) and fs > 0, 'Frecuencia de muestreo invalida')
        return fs


def extract_feature_file(rep, windows_path, windows_hash, fs, expected_y, expected_g):
    REP_DIR.mkdir(parents=True, exist_ok=True)
    path = REP_DIR / f'18_{rep}_2080.npz'
    info = REP_DIR / f'18_{rep}_2080.json'
    cfg = {'version':VERSION, 'representation':rep, 'windows_sha256':windows_hash,
           'fs_hz':fs, 'n_windows':2080, 'window_size':3200, 'channels':24,
           'fft_window':'hann', 'fft_n':3200, 'stft_nperseg':512, 'stft_noverlap':256,
           'stft_boundary':None, 'stft_padded':False, 'eps':1e-12}
    if path.exists() or info.exists():
        require(path.exists() and info.exists(), f'Incomplete extraction: {rep}; inspect files')
        old = json.loads(info.read_text(encoding='utf-8'))
        require(old['config'] == cfg, f'Configuracion de representacion {rep} distinta')
        require(old['sha256'] == sha(path), f'Hash de {path} distinto del manifiesto')
        with np.load(path, allow_pickle=False) as z:
            require(np.array_equal(z['y_windows'], expected_y), 'Labels changed')
            require(np.array_equal(z['group_ids'], expected_g), 'IDs cambiaron')
            require(np.isfinite(z['X']).all(), 'Saved representation contains non-finite values')
            require(z['X'].shape[0] == 2080, 'Number of windows changed')
        print(f'[CACHE] {rep.upper()} valido: {path}', flush=True)
        return path
    started = time.perf_counter()
    D = (1601*24) if rep == 'fft' else (2*257*24)
    X = np.empty((2080,D), dtype=np.float32)
    with np.load(windows_path, allow_pickle=False) as a:
        yy = a['y_windows']; gg = a['group_ids']
        require(np.array_equal(yy, expected_y) and np.array_equal(gg,expected_g), 'Window data changed')
        
        raw_windows = a['X_windows']
        for i in range(0,2080,BATCH):
            t = np.asarray(raw_windows[i:i+BATCH],dtype=np.float64)
            require(np.isfinite(t).all(), f'NaN or Inf in windows {i}')
            if rep == 'fft':
                hann = np.hanning(3200).reshape(1,3200,1)
                z = np.fft.rfft(t*hann, n=3200, axis=1)
                p = np.abs(z)**2 / (fs*np.sum(hann**2))
                out = np.log10(p + 1e-12).reshape(len(t), -1)
            else:
                _,_,z = stft(t, fs=fs, window='hann', nperseg=512,
                              noverlap=256, nfft=512, axis=1,
                              boundary=None, padded=False)
                
                
                require(z.shape[1:3]==(257,24), f'Ejes STFT inesperados: {z.shape}')
                logp = np.log10(np.abs(z)**2 + 1e-12)
                avg = logp.mean(axis=-1)
                sd = logp.std(axis=-1)
                out = np.concatenate((avg.reshape(len(t),-1),
                                      sd.reshape(len(t),-1)), axis=1)
            require(out.shape==(len(t),D) and np.isfinite(out).all(), f'Extraction error: {rep}')
            X[i:i+len(t)] = out.astype(np.float32)
            if (i//BATCH+1)%40==0:
                print(f'  {rep.upper()} {i+len(t)}/2080 windows',flush=True)
    tmp = path.with_name(path.name+'.tmp')
    with open(tmp,'wb') as f:
        np.savez_compressed(f, X=X, y_windows=expected_y, group_ids=expected_g,
                            window_id=np.arange(2080,dtype=np.int32), fs_hz=fs)
    os.replace(tmp,path)
    elapsed = time.perf_counter()-started
    json_save(info,{'config':cfg,'shape':list(X.shape),'sha256':sha(path),
                    'seconds':round(elapsed,3), 'description':
                    ('FFT de ventana completa, log10 de potencia' if rep=='fft'
                     else 'STFT log-potencia, media y desviacion temporal')})
    print(f'[OK] {rep.upper()}: {X.shape}, {elapsed:.1f}s',flush=True)
    return path


def read_reference(method, seed, fold, budget, test_ids):
    folder = REF_DIR/f'seed_{seed:03d}'/f'fold_{fold:02d}'/f'L_{budget:02d}'
    p = folder/f'FINAL_{method}.npz'
    j = folder/f'FINAL_{method}.json'
    require(p.is_file() and j.is_file(), f'Missing Welch reference: {p} / {j}')
    r = json.loads(j.read_text(encoding='utf-8'))
    require(r.get('pred_sha256') == sha(p), 'Hash referencia Welch invalido')
    with np.load(p,allow_pickle=False) as z:
        ids=np.asarray(z['ids'],dtype=int)
        yt=np.asarray(z['truth'],dtype=int)
        yp=np.asarray(z['pred'],dtype=int)
    require(len(ids)==13 and set(ids)==set(map(int,test_ids)), 'Test Welch diferente')
    return [(int(i),int(t),int(pv)) for i,t,pv in zip(ids,yt,yp)]


def collect(mod, feature_files):
    
    rows_fold=[]; rows_oof=[]; rows_delta=[]
    yfull = None
    for rep in ('welch','fft','stft'):
        for seed in mod.SEEDS:
            for budget in mod.BUDGETS:
                for method in METHODS:
                    predictions={}; completed=0
                    for fold in range(1,6):
                        if rep=='welch':
                            
                            try:
                                zz=read_reference(method,seed,fold,budget,
                                                  feature_files['fold_test_ids'][fold])
                            except (FileNotFoundError,RuntimeError):
                                continue
                            secs=''; val=''
                        else:
                            folder=OUT/'corridas'/rep/f'seed_{seed:03d}'/f'fold_{fold:02d}'/f'L_{budget:02d}'
                            p=folder/f'FINAL_{method}.npz'; j=folder/f'FINAL_{method}.json'
                            if not(p.is_file() and j.is_file()):continue
                            r=json.loads(j.read_text(encoding='utf-8'))
                            require(r['pred_sha256']==sha(p),f'Hash invalido {p}')
                            with np.load(p,allow_pickle=False) as z:
                                zz=[(int(i),int(t),int(pv)) for i,t,pv in zip(z['ids'],z['truth'],z['pred'])]
                            secs=r['seconds_test_fit'];val=r['validation']['macro_f1']
                        for gid,yt,yp in zz:
                            require(gid not in predictions, f'Test duplicado {rep} {seed} {budget} {method}')
                            predictions[gid]=(yt,yp)
                        completed+=1
                        yt=np.array([q[1] for q in zz]); yp=np.array([q[2] for q in zz])
                        rows_fold.append({'representation':rep,'seed':seed,'budget':budget,
                                          'fold':fold,'method':method,'macro_f1':mod.measures(yt,yp)['macro_f1'],
                                          'accuracy':mod.measures(yt,yp)['accuracy'],
                                          'seconds_test_fit':secs,'validation_macro_f1':val})
                    if len(predictions)==65 and completed==5:
                        ys=np.array([predictions[g][0] for g in sorted(predictions)])
                        ps=np.array([predictions[g][1] for g in sorted(predictions)])
                        result=mod.measures(ys,ps)
                        rows_oof.append({'representation':rep,'seed':seed,'budget':budget,
                                         'method':method,'macro_f1':result['macro_f1'],
                                         'accuracy':result['accuracy'],'balanced_accuracy':result['balanced_accuracy']})
    ref={(r['representation'],r['seed'],r['budget'],r['method']):r for r in rows_oof}
    for rep in ('fft','stft'):
        for seed in mod.SEEDS:
            for b in mod.BUDGETS:
                for m in METHODS:
                    a=ref.get((rep,seed,b,m)); w=ref.get(('welch',seed,b,m))
                    if a and w:
                        rows_delta.append({'representation':rep,'seed':seed,'budget':b,'method':m,
                                           'delta_vs_welch_macro_f1':a['macro_f1']-w['macro_f1'],
                                           'delta_vs_welch_accuracy':a['accuracy']-w['accuracy']})
    summary=[]
    for rep in ('welch','fft','stft'):
        for b in mod.BUDGETS:
            for m in METHODS:
                rr=[r for r in rows_oof if (r['representation'],r['budget'],r['method'])==(rep,b,m)]
                if rr:
                    scores=np.array([r['macro_f1'] for r in rr],dtype=float)
                    accs=np.array([r['accuracy'] for r in rr],dtype=float)
                    summary.append({'representation':rep,'budget':b,'method':m,'n_seeds':len(rr),
                                    'macro_f1_mean':float(scores.mean()),
                                    'macro_f1_sd':float(scores.std(ddof=1)) if len(scores)>1 else 0.0,
                                    'accuracy_mean':float(accs.mean()),
                                    'accuracy_sd':float(accs.std(ddof=1)) if len(accs)>1 else 0.0})
    for name,content in [('18_resultados_fold.csv',rows_fold),('18_resultados_oof.csv',rows_oof),
                         ('18_diferencias_vs_welch.csv',rows_delta),('18_resumen_comparativo.csv',summary)]:
        csv_save(OUT/name,content)
    return len([r for r in rows_fold if r['representation']!='welch']), len(rows_oof), summary


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--audit-only',action='store_true',help='Validate inputs without extracting features or training')
    p.add_argument('--max-jobs',type=int,default=0,help='Maximum number of new final fits per run; 0=all')
    args=p.parse_args()
    require(args.max_jobs>=0,'max-jobs negativo')
    start=time.perf_counter();mod=load_15()
    Xw,y,g,ids,exp_y,lookup=mod.load_data()
    whash=sha(mod.SOURCE)
    audit15=REF_DIR/'auditoria.json'
    require(audit15.is_file(), 'Missing auditoria.json from script 15')
    a15=json.loads(audit15.read_text(encoding='utf-8'))
    require(a15['source_sha256']==whash, 'Welch data for script 15 do not match its audit')
    wpath=find_windows()
    fs=window_source_metadata(wpath,y,g)
    winhash=sha(wpath)
    outer=list(mod.folds(ids,exp_y))
    fold_test_ids={fold:np.asarray(test,dtype=int) for fold,train,val,test in outer}
    
    for seed in mod.SEEDS:
        for fold,train,val,test in outer:
            budgets=mod.nested(train,lookup,seed,fold)
            for budget,(labeled,unlab) in budgets.items():
                require(len(labeled)==budget and len(unlab)==39-budget,'Cuotas inesperadas')
                for method in METHODS:
                    read_reference(method,seed,fold,budget,test)
    manifest={'version':VERSION,'script_sha256':sha(Path(__file__)),
              'script15_sha256':sha(SCRIPT15),'welch_source_sha256':whash,
              'windows_source_sha256':winhash,'windows_path':str(wpath),
              'seeds':list(mod.SEEDS),'budgets':list(mod.BUDGETS),
              'feature_topk':1024,'methods':list(METHODS),
              'new_jobs_expected':EXPECTED,'welch_reference_jobs':150,
              'fs_hz':fs,'python':sys.version.split()[0], 'sklearn':sklearn.__version__,
              'notes':['Welch reuses results from script 15 without refitting',
                       'STFT uses mean and standard deviation of the log spectrogram and is not equivalent to Welch',
                       'ANOVA selection and scaling fitted using L only',
                       'Hyperparameter selection uses 13 additional labeled validation acquisitions',
                       'Same 65 test acquisitions across five seeds; retrospective analysis']}
    OUT.mkdir(parents=True,exist_ok=True)
    prior=OUT/'18_manifiesto.json'
    if prior.exists():
        prev=json.loads(prior.read_text(encoding='utf-8'))
        for k in ('version','script15_sha256','welch_source_sha256','windows_source_sha256'):
            require(prev[k]==manifest[k],f'Change in {k}: retain existing results and audit')
        require(prev['script_sha256']==manifest['script_sha256'],
                'Script 18 changed after the runs started; review before resuming')
    json_save(prior,manifest)
    print('AUDIT OK: 65 acquisitions | 5 folds | 5 seeds | 3 budgets |',
          '150 Welch results verified | 300 additional results pending/possible',flush=True)
    print('Dataset windows:',wpath,flush=True)
    if args.audit_only:
        print('Auditoria completada en %.2fs'%(time.perf_counter()-start));return
    new=0;failed=0
    paths={}
    try:
        for rep in REPS:
            paths[rep]=extract_feature_file(rep,wpath,winhash,fs,y,g)
            with np.load(paths[rep],allow_pickle=False) as z:
                X=z['X'].astype(np.float32)
                require(np.array_equal(z['y_windows'],y) and np.array_equal(z['group_ids'],g),
                        f'Metadatos de {rep} alterados')
            featurehash=sha(paths[rep])
            for seed in mod.SEEDS:
                for fold,train,val,test in outer:
                    budgets=mod.nested(train,lookup,seed,fold)
                    for budget,(lab,unlab) in budgets.items():
                        folder=OUT/'corridas'/rep/f'seed_{seed:03d}'/f'fold_{fold:02d}'/f'L_{budget:02d}'
                        folder.mkdir(parents=True,exist_ok=True)
                        L,U,V,T=[np.flatnonzero(np.isin(g,gg)) for gg in (lab,unlab,val,test)]
                        require(list(map(len,(L,U,V,T)))==[budget*32,(39-budget)*32,416,416],
                                'Tamano de split incompatible')
                        uncompleted=[m for m in METHODS if not (folder/f'FINAL_{m}.json').exists()]
                        if args.max_jobs and new>=args.max_jobs and uncompleted:
                            print('Limite de --max-jobs alcanzado; repetir para reanudar',flush=True)
                            return
                        
                        xx=mod.preprocess(X,y,g,L,seed,fold,budget,folder,featurehash)
                        for method in METHODS:
                            was=(folder/f'FINAL_{method}.json').exists()
                            if args.max_jobs and new>=args.max_jobs and not was:
                                print('Limite de --max-jobs alcanzado; repetir para reanudar',flush=True)
                                return
                            t0=time.perf_counter()
                            try:
                                r=mod.run_model(method,mod.GRIDS[method],xx,y,g,L,U,V,T,
                                                seed,fold,budget,folder,featurehash)
                                if not was:new+=1
                                print(f'{rep.upper():4s} seed={seed:02d} fold={fold} L={budget:02d} '
                                      f'{method:18s} F1={r["test"]["macro_f1"]:.4f} '
                                      f'{time.perf_counter()-t0:.1f}s',flush=True)
                            except Exception as e:
                                failed+=1
                                json_save(folder/f'ERROR_{method}.json',{'error':str(e),'traceback':traceback.format_exc()})
                                print(f'[ERROR] {rep} seed {seed} fold {fold} L{budget} {method}: {e}',flush=True)
                        del xx
            del X
    finally:
        done,oof,summary=collect(mod,{'fold_test_ids':fold_test_ids})
        json_save(OUT/'18_estado_ejecucion.json',
                  {'version':VERSION,'jobs_new_completed':done,'jobs_new_expected':EXPECTED,
                   'oof_rows_complete':oof,'new_jobs_in_this_run':new,'errors_in_this_run':failed,
                   'elapsed_seconds':round(time.perf_counter()-start,3),
                   'cpu':platform.processor(),'gpu_used':False,'python':sys.version.split()[0],
                   'sklearn':sklearn.__version__})
        print('\nFINAL: %d/%d new models | %d OOF results (including Welch) | %.2f s'
              %(done,EXPECTED,oof,time.perf_counter()-start),flush=True)
        if done == EXPECTED:
            print('COMPARISON COMPLETED. File: '+str(OUT/'18_resumen_comparativo.csv'),flush=True)
        else:
            print('PARTIAL RUN: repeat the same command to resume.',flush=True)

if __name__=='__main__':
    main()
