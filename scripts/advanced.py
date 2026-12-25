"""Leakage-safe XGBoost comparison and upcoming match feed for IbraTIP."""
from collections import defaultdict, deque
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from pathlib import Path
import io
import json
from urllib.request import urlopen

import numpy as np
import pandas as pd
from xgboost import XGBClassifier

from forecast import LEAGUES, MARKETS, predict, masks

START_TEST = pd.Timestamp("2023-08-01")
FEATURES = ['league', 'home_games','away_games','home_rest','away_rest',
            'home_gf','home_ga','home_pts','away_gf','away_ga','away_pts',
            'home_at_home_gf','home_at_home_ga','home_at_home_pts',
            'away_on_road_gf','away_on_road_ga','away_on_road_pts',
            'home_recent_gf','home_recent_ga','home_recent_pts',
            'away_recent_gf','away_recent_ga','away_recent_pts']
XB = ['p_home','draw','p_away','over25','btts']
# The first class is away win, second draw, third home win.
def targets(d):
    x,y=d.x.to_numpy(),d.y.to_numpy()
    return np.where(x>y,2,np.where(x==y,1,0)), (x+y>=3).astype(int), ((x>0)&(y>0)).astype(int)

class History:
    def __init__(self):
        self.all=defaultdict(lambda:deque(maxlen=30))
        self.venue=defaultdict(lambda:deque(maxlen=15))
        self.last={}
    @staticmethod
    def avg(rows, n, fallback):
        arr=list(rows)[-n:]
        # Smooth with league-neutral pseudo-observations, especially promoted clubs.
        return ((np.asarray(arr).sum(axis=0) if arr else np.zeros(3))+4*np.asarray(fallback))/(len(arr)+4)
    def vector(self, lg, h, a, day):
        hk,ak=(lg,h),(lg,a)
        hs,as_=self.all[hk],self.all[ak]
        def rest(k):
            return min(35,(day-self.last[k]).days) if k in self.last else 14
        neutral=(1.35,1.35,1.35)
        return np.r_[lg,len(hs),len(as_),rest(hk),rest(ak),
              self.avg(hs,20,neutral), self.avg(as_,20,neutral),
              self.avg(self.venue[lg,h,1],12,(1.5,1.2,1.5)),
              self.avg(self.venue[lg,a,0],12,(1.2,1.5,1.2)),
              self.avg(hs,5,neutral),self.avg(as_,5,neutral)]
    def add(self,row):
        lg,h,a,day,x,y=row.league,row.home,row.away,row.day,row.x,row.y
        for team,venue,gf,ga in [(h,1,x,y),(a,0,y,x)]:
            result=(gf,ga,3 if gf>ga else 1 if gf==ga else 0)
            self.all[lg,team].append(result);self.venue[lg,team,venue].append(result)
            self.last[lg,team]=day

def features(d):
    hist=History()
    vectors=[]
    for day,block in d.groupby('day',sort=True):
        for row in block.itertuples():
            vectors.append(hist.vector(row.league,row.home,row.away,day))
        # All games on the same date see only results before that date.
        for row in block.itertuples():
            hist.add(row)
    return np.asarray(vectors,dtype=np.float32),hist

def fit_xgb(X,d):
    models=[]
    for i,y in enumerate(targets(d)):
        m=XGBClassifier(n_estimators=180,max_depth=3,learning_rate=.04,
              min_child_weight=12,subsample=.85,colsample_bytree=.85,
              reg_lambda=4,random_state=42,n_jobs=2,tree_method='hist',
              objective='multi:softprob' if i==0 else 'binary:logistic',
              eval_metric='mlogloss' if i==0 else 'logloss')
        m.fit(X,y);models.append(m)
    return models

def probs(models,X):
    a,b,c=[m.predict_proba(X) for m in models]
    return np.c_[a[:,2],a[:,1],a[:,0],b[:,1],c[:,1]]

def walk(d,X):
    # Fixed parameters, refit at the start of each quarter; no future scores.
    rows=[]
    for period,block in d[d.day>=START_TEST].groupby(d[d.day>=START_TEST].day.dt.to_period('Q')):
        cutoff=max(period.start_time,START_TEST)
        prior=d.day<cutoff
        model=fit_xgb(X[prior],d[prior])
        new=block[['day','league','home','away','x','y']].copy()
        new['xgb_trained_to']=str(d.loc[prior,'day'].max().date())
        new[XB]=probs(model,X[block.index]);rows.append(new)
    return pd.concat(rows,ignore_index=True)

def read_csv_url(url):
    with urlopen(url,timeout=35) as response:
        raw=response.read()
    try:return pd.read_csv(io.BytesIO(raw),encoding='utf-8-sig',low_memory=False)
    except UnicodeDecodeError:return pd.read_csv(io.BytesIO(raw),encoding='cp1252',low_memory=False)

def odds_history(today, cache=Path('odds_cache')):
    cache.mkdir(exist_ok=True)
    jobs=[(lg,code,yr) for lg,code in LEAGUES.items() for yr in range(2023,today.year+int(today.month>=8))]
    def one(job):
        lg,code,yr=job
        path=cache/f'{code}-{yr}.csv'
        # Completed seasons can be cached; current season always refreshed.
        try:
            if path.exists() and yr<today.year-int(today.month<8):
                raw=pd.read_csv(path,low_memory=False)
            else:
                raw=read_csv_url(f'https://football-data.co.uk/mmz4281/{yr%100:02}{(yr+1)%100:02}/{code}.csv')
                raw.to_csv(path,index=False)
            cols=['Date','HomeTeam','AwayTeam','FTHG','FTAG','AvgCH','AvgCD','AvgCA','AvgC>2.5','AvgC<2.5']
            keep=raw.loc[raw.Div==code].reindex(columns=cols)
            keep=keep.rename(columns=dict(Date='day',HomeTeam='home',AwayTeam='away',FTHG='x',FTAG='y'))
            keep['day']=pd.to_datetime(keep.day,format='mixed',dayfirst=True,errors='coerce')
            keep['league']=lg
            return keep[keep.day.notna()&(keep.day<pd.Timestamp(today))].dropna(subset=['x','y']),None
        except Exception as e:return None,f'{code}/{yr}: {type(e).__name__}: {e}'
    with ThreadPoolExecutor(max_workers=6) as pool: results=list(pool.map(one,jobs))
    frames=[x for x,e in results if x is not None]
    errors=[e for x,e in results if e]
    if not frames:return pd.DataFrame(),errors
    q=pd.concat(frames,ignore_index=True)
    key=['day','league','home','away','x','y']
    return q.drop_duplicates(key,keep=False),errors

def evaluate(dc,xgb,odds):
    keys=['day','league','home','away','x','y']
    p=dc.merge(xgb,on=keys,validate='one_to_one',suffixes=('','_xgb'))
    if len(p)!=len(dc) or (p.day<=pd.to_datetime(p.xgb_trained_to)).any():
        raise ValueError('Historical prediction keys or chronology mismatch')
    report={}
    actual=np.array(masks(p.x.values,p.y.values)).T
    for label,fields,which in [('1X2',XB[:3],[0,1,2]),('over25',['over25'],[4]),('btts',['btts'],[6])]:
        for tag,suffix in [('DC',''),('XGB','_xgb'),('league','')]:
            cols=['base_'+k for k in fields] if tag=='league' else [k+suffix for k in fields]
            err=float(((p[cols].values-actual[:,which])**2).sum(axis=1).mean())
            report.setdefault(label,{})[tag]=err
    out={'count':len(p),'brier':report,'odds':{}}
    if not odds.empty:
        q=p.merge(odds,on=keys,validate='one_to_one')
        for market,fields,prices,y in [('1X2',XB[:3],['AvgCH','AvgCD','AvgCA'],np.c_[q.x>q.y,q.x==q.y,q.x<q.y]),
                ('over25',['over25'],['AvgC>2.5','AvgC<2.5'],np.c_[q.x+q.y>=3,q.x+q.y<3])]:
            price=q[prices].apply(pd.to_numeric,errors='coerce').to_numpy()
            valid=np.isfinite(price).all(1)&(price>1).all(1)
            price,y=price[valid],y[valid]
            if not len(price):continue
            market_p=(1/price)/(1/price).sum(axis=1,keepdims=True)
            result={'matched':int(len(price)),'total':int(len(p)),
                    'closing_brier':float(((market_p-y)**2).sum(axis=1).mean())}
            for tag,suffix in [('DC',''),('XGB','_xgb')]:
                pr=q[[k+suffix for k in fields]].to_numpy()[valid]
                if market=='over25':pr=np.c_[pr[:,0],1-pr[:,0]]
                result[tag+'_brier']=float(((pr-y)**2).sum(axis=1).mean())
                # Fixed diagnostic: one selection per match, model EV >= 5%,
                # odds assumed average closing quote, one notional unit.
                edge=pr*price-1; choice=edge.argmax(1)
                idx=np.arange(len(price));chosen=edge[idx,choice]>=.05
                returns=(price[idx,choice]*y[idx,choice]-1)[chosen]
                result[tag]={'n':int(chosen.sum()),'units':float(returns.sum()),
                    'roi':float(returns.mean()) if len(returns) else None}
            out['odds'][market]=result
    return out,p

def fixture_feed(pack,today):
    try:
        raw=read_csv_url('https://football-data.co.uk/fixtures.csv')
        raw=raw[raw.Div.isin(LEAGUES.values())].copy()
        raw['day']=pd.to_datetime(raw.Date,format='mixed',dayfirst=True,errors='coerce')
        raw=raw[raw.day.notna()&(raw.day>=pd.Timestamp(today))]
        rows=[];seen=set();unmapped=[]
        for _,row in raw.sort_values('day').iterrows():
            code,h,a=row.Div,row.HomeTeam,row.AwayTeam
            key=(code,h,a,str(row.day.date()))
            if key in seen:continue
            seen.add(key)
            m=pack['leagues'][code]
            if h not in m['teams'] or a not in m['teams']:
                unmapped.append({'league':code,'home':h,'away':a});continue
            quoted={}
            for key,col in [('0','AvgH'),('1','AvgD'),('2','AvgA'),('5','Avg>2.5'),('6','Avg<2.5')]:
                value=pd.to_numeric(row.get(col),errors='coerce')
                if pd.notna(value) and np.isfinite(value) and value>1:
                    quoted[key]=float(value)
            rows.append({'odds':quoted,'league':code,'home':h,'away':a,'date':str(row.day.date()),
                         'time':str(getattr(row,'Time','')) if pd.notna(getattr(row,'Time',None)) else ''})
        return {'status':'ok','as_of':str(today),'source':'https://football-data.co.uk/fixtures.csv','matches':rows,'unmapped':unmapped}
    except Exception as e:
        return {'status':'unavailable','as_of':str(today),'source':'https://football-data.co.uk/fixtures.csv','matches':[],'error':type(e).__name__+': '+str(e)}

def extend(pack,d,dc,today,refresh):
    d=d.sort_values(['day','league','home']).reset_index(drop=True)
    X,hist=features(d)
    xb=walk(d,X)
    odds,errors=odds_history(today) if refresh else (pd.DataFrame(),[])
    report,combined=evaluate(dc,xb,odds)
    report['odds_errors']=errors
    full=fit_xgb(X,d)
    for lg,code in LEAGUES.items():
        m=pack['leagues'][code]
        pairs=[(h,a) for h in m['teams'] for a in m['teams'] if h!=a]
        vals=np.array([hist.vector(lg,h,a,pd.Timestamp(today)) for h,a in pairs],dtype=np.float32)
        pred=probs(full,vals)
        m['xgb']={h:{} for h in m['teams']}
        for (h,a),p in zip(pairs,pred):m['xgb'][h][a]=[round(float(v),7) for v in p]
    pack['advanced']=report
    pack['fixtures']=fixture_feed(pack,today) if refresh else {'status':'historical','matches':[]}
    return combined
