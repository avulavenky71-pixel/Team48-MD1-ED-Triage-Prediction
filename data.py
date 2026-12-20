"""Synthetic fixture and strict import of benchmark train/test exports."""
import numpy as np
import pandas as pd

VITALS = ['temperature','heartrate','resprate','o2sat','sbp','dbp']
NUM = ['age','acuity','pain'] + VITALS
CAT = ['gender','arrival_transport']
LABEL = 'outcome_hospitalization'
FIELDS = ['stay_id', LABEL] + NUM + CAT


def synthetic():
    rng = np.random.default_rng(48)
    n = 2500
    severity = rng.normal(size=n)
    age = rng.integers(18, 91, n)
    acuity = np.clip(np.rint(3 - severity + rng.normal(0, .6, n)), 1, 5)
    ambulance = rng.random(n) < .35
    # Arbitrary test distribution. This is not a clinical scoring rule.
    z = -.7 + .025*(age-50) + .6*(3-acuity) + .35*severity + .4*ambulance
    frame = pd.DataFrame(dict(stay_id=np.arange(n), age=age, acuity=acuity,
        pain=rng.integers(0,11,n), gender=rng.choice(['F','M'],n),
        arrival_transport=np.where(ambulance,'AMBULANCE','WALK IN'),
        outcome_hospitalization=rng.binomial(1, 1/(1+np.exp(-z)))))
    for name, center, effect, noise in zip(VITALS, [98,80,17,96,125,75],
                                          [.4,8,2,-1,5,3], [1,13,3,2,18,11]):
        frame[name] = center + effect*severity + rng.normal(0,noise,n)
        frame.loc[rng.random(n)<.04,name] = np.nan
    frame['o2sat'] = frame.o2sat.clip(upper=100)
    return frame.iloc[:2000].copy(), frame.iloc[2000:].copy()


def clean(frame):
    frame = frame.rename(columns={f'triage_{x}':x for x in NUM if x not in frame})
    missing = set(FIELDS)-set(frame)
    if missing:
        raise ValueError(f'Check benchmark column names. Missing {sorted(missing)}')
    x = frame[FIELDS].copy()
    if x.stay_id.isna().any() or not x.stay_id.is_unique:
        raise ValueError('Missing or duplicate stay ID')
    y = x[LABEL].replace({'True':1,'False':0})
    if y.isna().any() or set(y) != {0,1}:
        raise ValueError('Expected both binary outcome classes, with no missing labels')
    x[LABEL] = y.astype(int)
    for col in NUM:
        x[col] = pd.to_numeric(x[col], errors='coerce').replace([np.inf,-np.inf], np.nan)
    for col in CAT:
        x[col] = x[col].fillna('UNKNOWN').astype(str)
    return x.reset_index(drop=True)


def load(folder=None):
    frames = synthetic() if folder is None else (
        pd.read_csv(folder / name, low_memory=False,
                    usecols=lambda c: c in FIELDS or c in ['triage_'+x for x in NUM])
        for name in ['train.csv','test.csv'])
    train, test = map(clean,frames)
    if set(train.stay_id).intersection(test.stay_id):
        raise ValueError('Stay IDs overlap across splits')
    return train, test
