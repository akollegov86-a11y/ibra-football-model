"""Public match evidence; never transform predicted lineups into confirmed ones."""
import argparse
import csv
import gzip
import html
import io
import json
import re
import unicodedata
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path
from urllib.request import urlopen

LEAGUES={'E0':('eng.1',47,'premier-league'),'SP1':('esp.1',87,'laliga'),
         'I1':('ita.1',55,'serie-a'),'D1':('ger.1',54,'bundesliga'),'F1':('fra.1',53,'ligue-1')}
FPL='https://fantasy.premierleague.com/api/bootstrap-static/'
SAM='https://www.samsports.io/football/injuries'
FD='https://football-data.co.uk/fixtures.csv'
ESPN='https://site.api.espn.com/apis/site/v2/sports/soccer/'
FOT='https://www.fotmob.com'
def norm(s):
    return ' '.join(re.findall(r'[a-z0-9]+',unicodedata.normalize('NFKD',str(s)).encode('ascii','ignore').decode().lower()))
ALIASES={}
for group in [
 'Bournemouth|AFC Bournemouth','Brighton|Brighton & Hove Albion|Brighton and Hove Albion',
 'Coventry|Coventry City','Hull|Hull City','Ipswich|Ipswich Town','Leeds|Leeds United',
 'Man City|Manchester City','Man United|Manchester United|Man Utd','Newcastle|Newcastle United',
 "Nott'm Forest|Nottingham Forest|Nottm Forest",'Tottenham|Tottenham Hotspur|Spurs',
 'West Ham|West Ham United','Wolves|Wolverhampton Wanderers','Ath Bilbao|Athletic Club|Athletic Bilbao',
 'Ath Madrid|Atletico Madrid|Atletico de Madrid','Alaves|Deportivo Alaves','Betis|Real Betis',
 'Celta|Celta Vigo|RC Celta','Espanol|Espanyol|RCD Espanyol','La Coruna|Deportivo La Coruna|Deportivo',
 'Santander|Racing Santander|Racing de Santander','Sociedad|Real Sociedad','Vallecano|Rayo Vallecano',
 'Oviedo|Real Oviedo','Valladolid|Real Valladolid','Las Palmas|UD Las Palmas',
 'Inter|Inter Milan|Internazionale','Milan|AC Milan','Roma|AS Roma','Verona|Hellas Verona',
 'Como|Como 1907','Parma|Parma Calcio','Genoa|Genoa CFC','Pisa|Pisa SC',
 'Augsburg|FC Augsburg','Bayern Munich|Bayern Munchen|FC Bayern Munchen|Bayern',
 'Dortmund|Borussia Dortmund','Ein Frankfurt|Eintracht Frankfurt|Frankfurt',
 'FC Koln|1 FC Koln|FC Cologne|Cologne','Freiburg|SC Freiburg','Hamburg|Hamburger SV|HSV',
 'Heidenheim|1 FC Heidenheim|1 FC Heidenheim 1846','Hoffenheim|TSG Hoffenheim|TSG 1899 Hoffenheim',
 'Leverkusen|Bayer Leverkusen|Bayer 04 Leverkusen',"M'gladbach|Borussia Monchengladbach|Gladbach",
 'Mainz|Mainz 05|1 FSV Mainz 05','RB Leipzig|Leipzig','St Pauli|FC St Pauli',
 'Stuttgart|VfB Stuttgart','Union Berlin|1 FC Union Berlin','Werder Bremen|SV Werder Bremen',
 'Wolfsburg|VfL Wolfsburg','Elversberg|SV Elversberg|SV 07 Elversberg','Schalke 04|FC Schalke 04|Schalke',
 'Paderborn|SC Paderborn 07|SC Paderborn','Paris SG|Paris Saint-Germain|PSG',
 'Paris FC','Lyon|Olympique Lyonnais','Marseille|Olympique Marseille|Olympique de Marseille',
 'Nice|OGC Nice','Rennes|Stade Rennais|Stade Rennais FC','Lens|RC Lens','Lille|LOSC Lille',
 'Monaco|AS Monaco','Nantes|FC Nantes','Brest|Stade Brestois|Brest 29','Lorient|FC Lorient',
 'Le Havre|Le Havre AC','Metz|FC Metz','Auxerre|AJ Auxerre','Angers|Angers SCO',
 'Strasbourg|RC Strasbourg|Strasbourg Alsace','Toulouse|Toulouse FC','Le Mans|Le Mans FC']:
    names=group.split('|')
    for x in names:ALIASES[norm(x)]=norm(names[0])
def club(s):return ALIASES.get(norm(s),norm(s))
def identity(name):return norm(name).split()
def similar(a,b):
    x,y=identity(a),identity(b)
    if not x or not y:return False
    if x==y:return True
    if min(len(x),len(y))>=2 and (x==y[:len(x)] or y==x[:len(y)]):return True
    return len(x)>=2 and len(y)>=2 and x[-1]==y[-1] and x[0][0]==y[0][0] and (x[0]==y[0] or len(x[0])==1 or len(y[0])==1)
def match_name(name,rows):
    exact=[x for x in rows if norm(x['name'])==norm(name)]
    if len(exact)==1:return exact[0]
    near=[x for x in rows if similar(x['name'],name)]
    return near[0] if len(near)==1 else None
def match_player(q,rows):
    hit=match_name(q['name'],rows)
    if hit or q.get('shirt') in (None,''):return hit
    tokens=identity(q['name'])
    hits=[r for r in rows if str(r.get('shirt'))==str(q['shirt']) and tokens and identity(r['name'])
          and (tokens[0]==identity(r['name'])[0] or tokens[-1]==identity(r['name'])[-1])]
    return hits[0] if len(hits)==1 else None
def fetch(url):
    with urlopen(url,timeout=22) as f:b=f.read()
    if not b:raise ValueError('empty response')
    return gzip.decompress(b) if b[:2]==b'\x1f\x8b' else b
def data(url):return json.loads(fetch(url))
def nextdata(url):
    raw=fetch(url).decode('utf8')
    m=re.search(r'<script[^>]*id="__NEXT_DATA__"[^>]*>(.*?)</script>',raw,re.S)
    if not m:raise ValueError('missing page data')
    return json.loads(m[1])['props']['pageProps']
def cleanstr(x):return html.unescape(re.sub(r'<[^>]+>','',x or '')).strip()
def sam_rows(raw):
    rows=[]
    for block in re.findall(r'<tr\b[^>]*>(.*?)</tr>',raw,re.S):
        def field(c):
            m=re.search(r'<(?:span|td)\b[^>]*class="'+c+r'"[^>]*>(.*?)</(?:span|td)>',block,re.S)
            return cleanstr(m[1]) if m else ''
        name=field('inj-name');team=field('inj-sub').split(' · ')[0]
        reason=field('inj-why')
        if not name or not team or not reason:continue
        lower=reason.lower()
        typ='suspension' if 'inj-suspended' in block or 'suspens' in lower or 'ban' in lower else ('other' if 'eligibility' in lower or 'international' in lower or 'personal' in lower else 'injury')
        rows.append({'name':name,'club':club(team),'type':typ,'detail':reason,'source':'SamSports','return':field('inj-back')})
    if not rows:raise ValueError('injury list not parsed')
    return rows
def fpl_rows(raw):
    teams={t['id']:club(t['name']) for t in raw['teams']};out=[]
    for p in raw['elements']:
        if p.get('removed') or p.get('status')=='u':continue
        name=' '.join(filter(None,[p.get('first_name'),p.get('second_name')]))
        out.append({'name':name,'club':teams.get(p['team']), 'type':{'i':'injury','d':'doubtful','s':'suspension','a':'available'}.get(p.get('status'),'unknown'),
          'detail':p.get('news') or '', 'source':'FPL','minutes':p.get('minutes'),'starts':p.get('starts'), 'updated':p.get('news_added')})
    return out
def fixtures():
    raw=fetch(FD).decode('utf-8-sig');return [
      {'league':row['Div'],'home':row['HomeTeam'],'away':row['AwayTeam'],
       'date':datetime.strptime(row['Date'],'%d/%m/%Y').date().isoformat()}
       for row in csv.DictReader(io.StringIO(raw)) if row.get('Div') in LEAGUES and row.get('Date')]
def fot_index(code):
    _,lid,slug=LEAGUES[code]
    p=nextdata(f'{FOT}/leagues/{lid}/matches/{slug}')
    events=p['fixtures']['allMatches']
    stat=next((v['fetchAllUrl'] for v in p.get('stats',{}).get('players',[]) if v.get('name')=='mins_played'),None)
    mins={}
    if stat:
        try:
            for row in data(stat)['TopLists'][0]['StatList']:mins[str(row['ParticiantId']),str(row['TeamId'])]=row['MinutesPlayed']
        except Exception:pass
    played=defaultdict(int)
    for e in events:
        s=e.get('status',{})
        if s.get('finished') and not s.get('cancelled') and not s.get('awarded'):
            for k in ['home','away']:played[str(e[k]['id'])]+=1
    return events,mins,played
def espn_index(code,day):
    league=LEAGUES[code][0]
    return data(f'{ESPN}{league}/scoreboard?dates={day.replace("-","")}')['events']
def is_pair(f,h,a):return club(f['home'])==club(h) and club(f['away'])==club(a)
def fot_event(f,events):
    found=[e for e in events if e['status'].get('utcTime','')[:10]==f['date'] and is_pair(f,e['home']['name'],e['away']['name'])]
    return found[0] if len(found)==1 else None
def esp_event(f,events):
    found=[]
    for e in events:
        if e.get('date','')[:10]!=f['date']:continue
        c={v['homeAway']:v['team'] for v in e.get('competitions',[{}])[0].get('competitors',[])}
        if set(c)=={'home','away'} and is_pair(f,c['home']['displayName'],c['away']['displayName']):found.append(e)
    return found[0] if len(found)==1 else None
def extract_fot(p,event):
    g=p['general'];l=p['content'].get('lineup') or {}
    if str(g.get('matchId'))!=str(event['id']):raise ValueError('wrong match id')
    t=l.get('lineupType')
    out={}
    for side in ['home','away']:
        z=l.get(side+'Team') or {}
        if not z:continue
        if str(z.get('id'))!=str(event[side]['id']):raise ValueError('wrong team id')
        stars=z.get('starters') or [];bench=z.get('subs') or []
        player=lambda q:{'name':q['name'],'id':str(q.get('id','')),'shirt':q.get('shirtNumber')}
        lost=[]
        for q in z.get('unavailable') or []:
            u=q.get('unavailability') or {}
            typ=u.get('type') if u.get('type') in ('injury','suspension','doubtful') else 'other'
            lost.append({**player(q),'type':typ,'source':'FotMob','detail':'','return':u.get('expectedReturn')})
        out[side]={'mode':('published' if t=='standard' and len(stars)==11 else 'predicted' if t=='predicted' and len(stars)==11 else 'unknown'),
          'starters':[player(q) for q in stars], 'bench':[player(q) for q in bench],
          'losses':lost,'formation':z.get('formation'),'team_id':str(z.get('id')),'has_loss_list':'unavailable'in z}
    return out
def extract_esp(p,event):
    if str(p['header'].get('id'))!=str(event['id']):raise ValueError('wrong ESPN match')
    out={}
    expected={q['homeAway']:str(q['team']['id']) for q in event['competitions'][0]['competitors']}
    for z in p.get('rosters',[]):
        side=z.get('homeAway')
        if side not in expected or str(z['team']['id'])!=expected[side]:raise ValueError('wrong ESPN team')
        ro=z.get('roster') or []
        def player(q):return {'name':q['athlete'].get('displayName') or q['athlete']['fullName'],'shirt':q.get('jersey')}
        stars=[player(q) for q in ro if q.get('starter') is True]
        bench=[player(q) for q in ro if q.get('starter') is False]
        out[side]={'mode':'published' if len(stars)==11 and len({norm(q['name']) for q in stars})==11 else 'unknown',
            'starters':stars,'bench':bench,'formation':z.get('formation')}
    return out
def role(minutes,games,starts=None):
    if games<3 or minutes is None:return 'unknown'
    share=starts/games if starts is not None else minutes/(90*games)
    return 'core' if share>=.6 else 'rotation' if share>=.25 else 'reserve'
def reconcile_lineups(f,e):
    fm=f.get('mode','unknown');em=e.get('mode','unknown')
    fs=f.get('starters',[]);es=e.get('starters',[])
    if fm==em=='published':
        matched=[match_player(q,es) for q in fs]
        state='confirmed_2' if len(fs)==len(es)==11 and all(matched) and len({norm(x['name']) for x in matched})==11 else 'conflict'
    elif 'published'in (fm,em):state='confirmed_1'
    elif fm=='predicted':state='predicted'
    else:state='unknown'
    chosen=es if em=='published' else fs if fm in ('published','predicted') else []
    bench=e.get('bench',[]) if em=='published' else f.get('bench',[]) if fm=='published' else []
    return state,chosen,bench
def combine_losses(groups,stars,explicit_available=()):
    out=[]
    # A source can only count once. Missing rows are not evidence of availability.
    for rows in groups:
        for q in rows:
            r=match_name(q['name'],out)
            evidence={k:q.get(k) for k in ['source','type','detail','return','updated']}
            if r is None:
                r={'name':q['name'],'id':q.get('id'),'evidence':[]};out.append(r)
            if q.get('id') and not r.get('id'):r['id']=q['id']
            if evidence['source'] not in {v['source'] for v in r['evidence']}:r['evidence'].append(evidence)
    for r in out:
        kinds={v['type'] for v in r['evidence']}
        contradicted=bool(match_name(r['name'],list(explicit_available))) or bool(match_name(r['name'],stars))
        r['status']='conflict' if len(kinds)>1 or contradicted else 'confirmed_2' if len(r['evidence'])>=2 else 'single_source'
    return out
def build_match(f,fi,ei,fpl,sam):
    result={**f,'sources':{},'teams':{},'errors':[]}
    events,mins,played=fi or ([],{},{});fe=fot_event(f,events);ee=esp_event(f,ei or [])
    details={};esp={}
    if fe:
        url=FOT+fe['pageUrl'];result['sources']['FotMob']=url
        try:details=extract_fot(nextdata(url),fe)
        except Exception as e:result['errors'].append('FotMob: '+str(e))
    else:result['errors'].append('FotMob: event not matched')
    if ee:
        result['sources']['ESPN']=f'https://www.espn.com/soccer/match/_/gameId/{ee["id"]}'
        try:esp=extract_esp(data(f'{ESPN}{LEAGUES[f["league"]][0]}/summary?event={ee["id"]}'),ee)
        except Exception as e:result['errors'].append('ESPN: '+str(e))
    else:result['errors'].append('ESPN: event not matched')
    if fpl and f['league']=='E0':result['sources']['FPL']=FPL
    if sam:result['sources']['SamSports']=SAM
    for side in ['home','away']:
        fm=details.get(side,{});em=esp.get(side,{})
        state,stars,bench=reconcile_lineups(fm,em)
        clubname=club(f[side]);fps=[p for p in fpl if p['club']==clubname] if f['league']=='E0' else []
        sms=[p for p in sam if p['club']==clubname]
        games=played.get(fm.get('team_id'),0)
        if not games and fe:games=played.get(str(fe[side]['id']),0)
        tid=str(fe[side]['id']) if fe else ''
        def enrich(q):
            fotmatch=match_player(q,fm.get('starters',[])+fm.get('bench',[])+fm.get('losses',[]))
            pid=str(q.get('id') or (fotmatch.get('id') if fotmatch else ''))
            m=mins.get((pid,tid));p=match_name(q['name'],fps)
            starts=p['starts'] if p else None
            if m is None and p:m=p.get('minutes')
            return {**q,'role':role(m,games,starts),'minutes':m,'games':games,'starts':starts}
        published=stars if state.startswith('confirmed') or state=='conflict' else []
        losses=combine_losses([fm.get('losses',[]),[p for p in fps if p['type'] in ('injury','suspension','doubtful')],sms],published,[p for p in fps if p['type']=='available'])
        result['teams'][side]={'lineup_status':state,'starters':[enrich(q) for q in stars],
            'bench':[enrich(q) for q in bench],'losses':[enrich(q) for q in losses],
            'fot_mode':fm.get('mode','unknown'),'espn_mode':em.get('mode','unknown'),
            'fot_starters':[q['name'] for q in fm.get('starters',[])],'espn_starters':[q['name'] for q in em.get('starters',[])],
            'formation':em.get('formation') if em.get('mode')=='published' else fm.get('formation'),
            'fot_loss_list':fm.get('has_loss_list',False)}
    return result
def collect(today=None):
    now=datetime.now(timezone.utc);today=today or now.date()
    fx=[f for f in fixtures() if today.isoformat()<=f['date']<=(today+timedelta(days=2)).isoformat()]
    if not fx:return {'schema':1,'checked_at':now.isoformat(),'matches':[],'errors':[]}
    keys={(f['league'],f['date']) for f in fx};errors=[]
    def safe(name,fun):
        try:return fun()
        except Exception as e:errors.append(name+': '+str(e));return None
    with ThreadPoolExecutor(max_workers=4) as pool:
        fi={code:pool.submit(safe,'FotMob '+code,lambda code=code:fot_index(code)) for code in {f['league'] for f in fx}}
        ei={k:pool.submit(safe,'ESPN '+str(k),lambda k=k:espn_index(*k)) for k in keys}
        fp=pool.submit(safe,'FPL',lambda:fpl_rows(data(FPL))) if any(f['league']=='E0' for f in fx) else None
        sm=pool.submit(safe,'SamSports',lambda:sam_rows(fetch(SAM).decode('utf8')))
        fic={k:v.result() for k,v in fi.items()};eic={k:v.result() for k,v in ei.items()};fpl=fp.result() or [] if fp else [];sam=sm.result() or []
        jobs=[pool.submit(build_match,f,fic[f['league']],eic[f['league'],f['date']],fpl,sam) for f in fx]
        results=[j.result() for j in jobs]
    return {'schema':1,'checked_at':now.isoformat(),'matches':results,'errors':errors}
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--output',default='lineups.json')
    a=parser.parse_args()
    snapshot=collect()
    Path(a.output).write_text(json.dumps(snapshot,ensure_ascii=False,allow_nan=False),encoding='utf8')
    print('matches',len(snapshot['matches']),'errors',snapshot['errors'])
    for m in snapshot['matches']:print(m['home'],m['away'],[(x,z['lineup_status'],len(z['losses'])) for x,z in m['teams'].items()],m['errors'])
