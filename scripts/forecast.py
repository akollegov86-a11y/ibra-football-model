"""IbraTIP: score-only Dixon-Coles model, monthly out-of-time evaluation."""
import argparse
import io
import json
import os
from pathlib import Path
from datetime import date
from urllib.request import urlopen

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import gammaln

LEAGUES = {1:'E0', 5:'SP1', 7:'I1', 9:'F1', 11:'D1'}
MARKETS = ['p_home','draw','p_away','over15','over25','over35','btts','home15','away15']
OUT = Path('forecast')
COLS = ['day','league','home','away','x','y']


def clean(folder):
    raw = pd.read_csv(folder/'top5_season_match_details.csv')
    d = raw.drop(columns='league',errors='ignore').rename(columns=dict(match_day='day',league_id='league',home_team='home',
                                away_team='away',goals_home='x',goals_away='y')).copy()
    d.day = pd.to_datetime(d.day)
    d = d[d.league.isin(LEAGUES) & (d.day >= '2018-08-01') & (d.day < '2026-08-01')].copy()
    aliases = json.loads((folder/'coverage_report.json').read_text())['canonical_team_id_map']
    names = dict(zip(d.home_team_id,d.home))
    for side in ['home','away']:
        ids = d[side+'_team_id']
        d[side] = ids.map(lambda x: names.get(aliases.get(str(x)))).fillna(d[side])
    if d[COLS].isna().any().any():
        raise ValueError('Missing fixture fields')
    key = ['league','day','home','away']
    if d.groupby(key)[['x','y','status_norm']].nunique().max().max() > 1:
        raise ValueError('Conflicting duplicate fixture')
    n = len(d)
    d = d.drop_duplicates(key).copy()
    print('Raw:',n,'duplicates:',n-len(d))
    season = d.day.dt.year - (d.day.dt.month < 8).astype(int)
    season.loc[(d.league==7) & d.day.between('2020-08-01','2020-08-02')] = 2019
    # Relegation ties involve a club outside the regular round robin.
    keep = []
    for (lg, yr), block in d.groupby(['league',season]):
        size = 18 if lg==11 or (lg==9 and yr>=2023) else 20
        apps = pd.concat([block.home,block.away]).value_counts()
        clubs = apps[apps >= 20].index
        if len(clubs)!=size:
            raise ValueError(f'Check club identities in {lg}/{yr}')
        regular = block[block.home.isin(clubs) & block.away.isin(clubs)].sort_values('day')
        regular = regular[~((regular.league==7) & (regular.day=='2023-06-11') &
                            (regular.home=='Spezia') & (regular.away=='Verona'))]
        expected = 279 if lg==9 and yr==2019 else size*(size-1)
        if len(regular)!=expected or regular.duplicated(['home','away']).any():
            raise ValueError(f'Check schedule {lg}/{yr}: {len(regular)} vs {expected}')
        keep.append(regular.loc[regular.status_norm=='FT',COLS])
    return validate(pd.concat(keep))


def validate(d):
    goals = d[['x','y']].to_numpy(float)
    if (d[COLS].isna().any().any() or (d.home==d.away).any() or
            d.duplicated(['day','league','home','away']).any() or
            not np.isfinite(goals).all() or (goals<0).any() or (goals%1).any()):
        raise ValueError('Invalid results')
    return d.sort_values(['day','league','home']).reset_index(drop=True)


def refresh(d, today):
    blocks = [d]
    for lg, code in LEAGUES.items():
        for year in range(2026, today.year + int(today.month>=8)):
            url = f'https://football-data.co.uk/mmz4281/{year%100:02}{(year+1)%100:02}/{code}.csv'
            with urlopen(url,timeout=30) as stream:
                buf = stream.read()
            try:
                raw = pd.read_csv(io.BytesIO(buf),encoding='utf-8-sig')
            except UnicodeDecodeError:
                raw = pd.read_csv(io.BytesIO(buf),encoding='cp1252')
            a = raw.loc[raw.Div==code,['Date','HomeTeam','AwayTeam','FTHG','FTAG']].copy()
            a.columns = ['day','home','away','x','y']
            a.day = pd.to_datetime(a.day,dayfirst=True,format='mixed')
            a['league'] = lg
            a = a[(a.day < pd.Timestamp(today)) & a.x.notna() & a.y.notna()]
            if a.empty or a.day.min()<pd.Timestamp(year,8,1) or a.day.max()>=pd.Timestamp(year+1,8,1):
                raise ValueError('Check data dates: '+code)
            if a.duplicated(['home','away']).any():
                raise ValueError('Repeated home pair: '+code)
            blocks.append(a)
    return validate(pd.concat(blocks,ignore_index=True))


def fit(train, cutoff):
    if train.empty or train.day.max()>=cutoff:
        raise ValueError('Training must end before forecast date')
    teams = sorted(set(train.home)|set(train.away))
    idx = {name:i for i,name in enumerate(teams)}
    n = len(teams)
    h,a = (train[c].map(idx).to_numpy() for c in ['home','away'])
    x,y = (train[c].to_numpy(float) for c in ['x','y'])
    w = np.exp2(-(cutoff-train.day).dt.days.to_numpy()/365)
    # tau = 1 + rho * coefficient for the four low scores.
    m00,m01,m10,m11 = [(x==i)&(y==j) for i,j in [(0,0),(0,1),(1,0),(1,1)]]

    def objective(p):
        att,weak = p[2:2+n],p[2+n:-1]
        u,v = p[0]+att[h]+weak[a],p[1]+att[a]+weak[h]
        lam,mu = np.exp(u),np.exp(v)
        rho = p[-1]
        z = -lam*mu*m00 + lam*m01 + mu*m10 - m11
        tau = 1+rho*z
        if tau.min()<=0:
            return 1e30,np.zeros_like(p)
        loss = w@(lam+mu-x*u-y*v-np.log(tau)) + 3*(p[2:-1]@p[2:-1])+5*rho*rho
        du = w*(lam-x-rho*lam*(m01-mu*m00)/tau)
        dv = w*(mu-y-rho*mu*(m10-lam*m00)/tau)
        def agg(i,b):
            return np.bincount(i,weights=b,minlength=n)
        grad = np.r_[du.sum(),dv.sum(),agg(h,du)+agg(a,dv),
                     agg(a,du)+agg(h,dv),10*rho-w@(z/tau)]
        grad[2:-1] += 6*p[2:-1]
        return loss,grad

    p0 = np.r_[np.log([np.average(x,weights=w),np.average(y,weights=w)]),np.zeros(2*n+1)]
    res = minimize(objective,p0,jac=True,method='L-BFGS-B',
                   bounds=[(-1,1)]*2+[(-.75,.75)]*(2*n)+[(-.08,.03)],
                   options={'ftol':1e-11})
    if not res.success:
        raise RuntimeError(res.message)
    p = res.x
    return dict(base=p[:2].tolist(),rho=float(p[-1]),
                clubs={t:[float(p[2+i]),float(p[2+n+i])] for t,i in idx.items()})


def predict(model,home,away):
    clubs = model['clubs']
    ah,dh = clubs.get(home,(0,0))
    aa,da = clubs.get(away,(0,0))
    u,v = model['base']
    l,m = np.exp([u+ah+da,v+aa+dh])
    r = model['rho']
    k = np.arange(40)
    def pmf(rate):
        return np.exp(k*np.log(rate)-rate-gammaln(k+1))
    grid = np.outer(pmf(l),pmf(m))
    grid[:2,:2] *= [[1-l*m*r,1+l*r],[1+m*r,1-r]]
    if grid.min()<0 or abs(grid.sum()-1)>1e-8:
        raise ValueError('Invalid score grid')
    i,j = k[:,None],k[None,:]
    probs = [grid[mask].sum() for mask in masks(i,j)]
    best = np.unravel_index(grid.argmax(),grid.shape)
    return probs,float(l),float(m),f'{best[0]}:{best[1]}'


def masks(i,j):
    return [i>j,i==j,i<j,i+j>=2,i+j>=3,i+j>=4,(i>0)&(j>0),
            (i>=2)&(j>=0),(j>=2)&(i>=0)]


def backtest(d):
    rows = []
    for lg,group in d.groupby('league'):
        test = group[group.day>='2023-08-01']
        for month,part in test.groupby(test.day.dt.to_period('M')):
            cutoff = month.start_time
            train = group[group.day<cutoff]
            model = fit(train,cutoff)
            base = np.mean(masks(train.x.values,train.y.values),axis=1)
            for row in part.itertuples():
                p,l,m,best = predict(model,row.home,row.away)
                rows.append(dict(day=row.day,league=lg,home=row.home,away=row.away,
                    x=row.x,y=row.y,trained_to=train.day.max(),lambda_home=l,lambda_away=m,
                    mode=best,**dict(zip(MARKETS,p)),
                    **{'base_'+k:b for k,b in zip(MARKETS,base)}))
    return pd.DataFrame(rows)


def metrics(test):
    target = np.array(masks(test.x.values,test.y.values)).T
    report = []
    for label, cols in [('1X2',[0,1,2]),('over25',[4]),('btts',[6])]:
        def score(prefix):
            probs = test[[prefix+MARKETS[i] for i in cols]].values
            return float(((probs-target[:,cols])**2).sum(axis=1).mean())
        report.append(dict(market=label,model=score(''),baseline=score('base_')))
    return report


def run():
    parser = argparse.ArgumentParser()
    parser.add_argument('--refresh',action='store_true')
    args = parser.parse_args()
    d = clean(Path('coverage'))
    if args.refresh:
        d = refresh(d,date.today())
    OUT.mkdir(exist_ok=True)
    print(len(d),d.day.max())
    test = backtest(d)
    test.to_csv(OUT/'predictions.csv',index=False)
    report = metrics(test)
    print(len(test),report)
    pack = dict(metrics=report,count=len(test),total=len(d),leagues={})
    for lg,group in d.groupby('league'):
        end = group.day.max()
        model = fit(group,end+pd.Timedelta(days=1))
        start = pd.Timestamp(end.year-int(end.month<8),8,1)
        current = group[group.day>=start]
        model.update(date=str(end.date()),teams=sorted(set(current.home)|set(current.away)))
        pack['leagues'][LEAGUES[lg]] = model
    from advanced import extend
    as_of = date.today() if args.refresh else (d.day.max() + pd.Timedelta(days=1)).date()
    combined = extend(pack,d,test,as_of,args.refresh)
    combined.to_csv(OUT/'predictions.csv',index=False)
    (OUT/'validation.json').write_text(json.dumps(pack['advanced'],indent=2,allow_nan=False),encoding='utf-8')
    payload = json.dumps(pack,ensure_ascii=False,allow_nan=False)
    (OUT/'model.json').write_text(payload,encoding='utf-8')
    template = Path(__file__).with_name('calculator.html').read_text(encoding='utf-8')
    lineups_file=Path('live/lineups.json')
    snapshot=lineups_file.read_text(encoding='utf-8') if args.refresh and lineups_file.exists() else '{"schema":1,"matches":[]}'
    (OUT/'IbraTIP.html').write_text(template.replace('__DATA__',payload.replace('<',r'\u003c')).replace('__LINEUPS__',snapshot.replace('<',r'\u003c')),encoding='utf-8')
    if 'GITHUB_STEP_SUMMARY' in os.environ:
        with open(os.environ['GITHUB_STEP_SUMMARY'],'a') as f:
            print('## IbraTIP',len(test),'out-of-time predictions',file=f)
            print(pd.DataFrame(report).to_string(index=False),file=f)
            for code,obj in pack['leagues'].items():
                print(f"- {code} through {obj['date']}",file=f)


if __name__=='__main__':
    run()
