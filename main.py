"""Team 48 MD1. Defaults to synthetic data and local CPU models."""
import argparse
import json
import platform
import time
from importlib.metadata import version
from pathlib import Path
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from data import load, NUM, CAT, VITALS, LABEL

METRICS = ['AUROC','AUPRC_AP','Brier','slope']


def pipeline(name, seed, ablation, params):
    drop = {'all':[], 'no_acuity':['acuity'], 'no_vitals':VITALS}[ablation]
    prep = ColumnTransformer([
        ('numbers',make_pipeline(SimpleImputer(strategy='median',keep_empty_features=True),
                                 StandardScaler()),[c for c in NUM if c not in drop]),
        ('categories',OneHotEncoder(handle_unknown='ignore',sparse_output=False),CAT)])
    if name == 'lr':
        model = LogisticRegression(max_iter=1000)
    elif name == 'hist':
        model = HistGradientBoostingClassifier(random_state=seed, **params)
    elif name == 'mlp':
        model = MLPClassifier(hidden_layer_sizes=(32,16), early_stopping=True,
                              random_state=seed, max_iter=300)
    elif name == 'xgb':
        from xgboost import XGBClassifier
        model = XGBClassifier(random_state=seed,n_jobs=2,**params)
    elif name == 'lgbm':
        from lightgbm import LGBMClassifier
        model = LGBMClassifier(random_state=seed,n_jobs=2,verbosity=-1,**params)
    elif name == 'tabpfn':
        from tabpfn import TabPFNClassifier
        model = TabPFNClassifier(random_state=seed)
    return make_pipeline(prep,model)


def fit_predict(name, train, test, seed, ablation):
    def predict(a,b,params,rs):
        model = pipeline(name,rs,ablation,params)
        model.fit(a, a[LABEL])
        return model.predict_proba(b)[:,1]
    params = {}
    if name in ('hist','xgb','lgbm'):
        a,b = train_test_split(train,test_size=.2,random_state=seed,stratify=train[LABEL])
        grid = [dict(max_depth=d,learning_rate=r) for d in (3,6) for r in (.03,.1)]
        params = max(grid,key=lambda g:roc_auc_score(b[LABEL],predict(a,b,g,seed)))
    if name == 'tabpfn' and len(train)>5000:
        parts = np.array_split(np.random.default_rng(seed).permutation(len(train)),
                               int(np.ceil(len(train)/5000)))
        total = np.zeros(len(test))
        for i,idx in enumerate(parts):
            total += predict(train.iloc[idx],test,{},seed+i)
        return total/len(parts), {'ensemble_size':len(parts)}
    return predict(train,test,params,seed), params


def evaluate(y,p):
    q = np.clip(p,1e-7,1-1e-7)
    logits = np.log(q/(1-q))[:,None]
    slope = LogisticRegression(C=1e9,max_iter=1000).fit(logits,y).coef_[0,0] if np.ptp(q)>0 else np.nan
    return dict(AUROC=roc_auc_score(y,p),AUPRC_AP=average_precision_score(y,p),
                Brier=brier_score_loss(y,p),slope=slope)


def subgroups(test,p):
    age = pd.cut(test.age,[0,39,64,np.inf],labels=['18-39','40-64','65+'])
    for field,values in [('age',age)]+[(c,test[c]) for c in CAT]:
        rows = []
        for value,idx in test.groupby(values,observed=True).groups.items():
            y = test.loc[idx,LABEL]
            auc = roc_auc_score(y,p[idx]) if y.nunique()==2 else np.nan
            rows.append(dict(field=field,group=str(value),n=len(idx),positive=int(y.sum()),AUROC=auc))
        scores = [r['AUROC'] for r in rows if np.isfinite(r['AUROC'])]
        gap = max(scores)-min(scores) if len(scores)>1 else np.nan
        for r in rows:
            yield dict(**r,gap=gap)


def run():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--benchmark',type=Path,help='Approved secure folder with train.csv and test.csv')
    parser.add_argument('--models',nargs='+',choices=['lr','hist','mlp','xgb','lgbm','tabpfn'],
                        default=['lr','hist','mlp'])
    parser.add_argument('--ablations',action='store_true')
    args = parser.parse_args()
    mode = 'benchmark' if args.benchmark else 'synthetic'
    train,test = load(args.benchmark)
    out = (args.benchmark if args.benchmark else Path('.'))/'runs'/mode/time.strftime('%Y%m%d-%H%M%S')
    out.mkdir(parents=True,exist_ok=False)
    packages = ['numpy','pandas','scikit-learn','scipy','threadpoolctl']
    packages += [{'xgb':'xgboost','lgbm':'lightgbm','tabpfn':'tabpfn'}[m]
                 for m in args.models if m in ['xgb','lgbm','tabpfn']]
    meta = dict(mode=mode,python=platform.python_version(),system=platform.system(),
                machine=platform.machine(),versions={k:version(k) for k in packages},
                train=len(train),test=len(test))
    (out/'environment.json').write_text(json.dumps(meta,indent=2))
    scores,groups = [],[]
    print('Data:',mode,' Train:',len(train),' Test:',len(test),flush=True)
    for seed in [42,67,101]:
        order = np.random.default_rng(seed).permutation(len(train))
        for n in sorted({min(k,len(train)) for k in [500,1000,5000,10000,len(train)]}):
            sample = train.iloc[order[:n]]
            for features in (['all','no_acuity','no_vitals'] if args.ablations else ['all']):
                for name in args.models:
                    start = time.perf_counter()
                    p,params = fit_predict(name,sample,test,seed,features)
                    key = dict(data=mode,model=name,features=features,size=n,seed=seed)
                    scores.append(dict(**key,**evaluate(test[LABEL],p),params=json.dumps(params),
                                       seconds=time.perf_counter()-start))
                    groups.extend(dict(**key,**row) for row in subgroups(test,p))
                    if args.benchmark:
                        dest = out/f'{name}_{features}_{n}_{seed}'
                        dest.mkdir()
                        pd.DataFrame({'stay_id':test.stay_id,'prob':p}).to_csv(dest/'preds.csv',index=False)
    df = pd.DataFrame(scores)
    df.to_csv(out/'metrics.csv',index=False)
    pd.DataFrame(groups).to_csv(out/'groups.csv',index=False)
    summary = df.groupby(['data','model','features','size'])[METRICS].agg(['mean','std'])
    summary.columns = ['_'.join(c) for c in summary.columns]
    summary.to_csv(out/'summary.csv')
    print(summary.round(4).to_string())
    print('Saved in',out)


if __name__ == '__main__':
    with threadpool_limits(limits=1):
        run()
