import pyreadr,pandas as pd,numpy as np,unicodedata,json,re,os,warnings,joblib
warnings.filterwarnings('ignore')
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.model_selection import GroupKFold
from sklearn.metrics import r2_score


D='data/'
rd=lambda n:list(pyreadr.read_r(f'{D}big5_player_{n}.rds').values())[0]
K=['Url','Season_End_Year','Squad','Comp']
spec={
    'standard':['Player','Pos','Age','Born','Min_Playing','G_minus_PK','Ast','npxG_Expected','xAG_Expected'],
    'shooting':['Sh_Standard','SoT_Standard'],'passing':['Cmp_Total','Cmp_percent_Total','Cmp_Long','KP','PPA','CrsPA'],
    'defense':['TklW_Tackles','Int','Clr','Blocks_Blocks','Tkl+Int','Lost_Challenges'],
    'possession':['Succ_Take','Att Pen_Touches'],'misc':['Recov','Won_Aerial','Lost_Aerial','Fld']
    }

df=None

for n,c in spec.items():
    t=rd(n)
    t=t[(t.Season_End_Year>=2018)&(t.Season_End_Year<=2024)][K+c].drop_duplicates(K)
    df=t if df is None else df.merge(t.drop(columns=[x for x in c if x in df.columns]),on=K,how='inner')

pt = rd('playing_time')

pt = pt[
    (pt.Season_End_Year >= 2018) &
    (pt.Season_End_Year <= 2024)
    ][K + ['onxGA_Team.Success..xG']].drop_duplicates(K)

df = df.merge(pt, on=K, how='left')

for c in df.columns:
    if c not in K+['Player','Pos']: df[c]=pd.to_numeric(df[c],errors='coerce')

df=df.rename(columns={'Min_Playing':'min','G_minus_PK':'npg_t','npxG_Expected':'npxg_t','xAG_Expected':'xag_t'})
df=df.sort_values('min',ascending=False).drop_duplicates(['Url','Season_End_Year'])

R=pd.read_csv('data/league_ranks.csv');df=df.merge(R[['Comp','Season_End_Year','Squad','rank','N']],on=['Comp','Season_End_Year','Squad'],how='inner')
df['rank_pct']=(df.N-df['rank'])/(df.N-1);df['min_share']=(df['min']/(2*(df.N-1)*90)).clip(upper=1)

n90=df['min']/90;per=lambda c:df[c]/n90

df['onxga90'] = df['onxGA_Team.Success..xG'] / n90

for a,b in [
    ('npg','npg_t'),
    ('npxg','npxg_t'),
    ('ast','Ast'),
    ('xag','xag_t'),
    ('sh','Sh_Standard'),
    ('sot','SoT_Standard'),
    ('kp','KP'),
    ('ppa','PPA'),
    ('succ','Succ_Take'),
    ('attpen','Att Pen_Touches'),
    ('tklw','TklW_Tackles'),
    ('int','Int'),
    ('tklint','Tkl+Int'),
    ('clr','Clr'),
    ('blk','Blocks_Blocks'),
    ('dpast','Lost_Challenges'),
    ('recov','Recov'),
    ('cmp90', 'Cmp_Total'),
    ('long','Cmp_Long'),
    ('crspa','CrsPA'),
    ('fld','Fld')
]: 
    df[a]=per(b)
df['cmp']=df['Cmp_percent_Total']
df['aer']=100*df.Won_Aerial/(df.Won_Aerial+df.Lost_Aerial).replace(0,np.nan)
for k,v in [('c_pl','Premier League'),('c_ll','La Liga'),('c_sa','Serie A'),('c_bl','Bundesliga')]: df[k]=(df.Comp==v).astype(int)
df['year']=df.Season_End_Year
df['posg']=df.Pos.astype(str).str.split(',').str[0].map({'FW':'Attacker','MF':'Midfielder','DF':'Defender'})
df=df[df.posg.notna()&(df['min']>=450)].copy()

def norm(s):
    s=unicodedata.normalize('NFKD',str(s)).encode('ascii','ignore').decode().lower().replace('-',' ')
    return ' '.join(sorted(re.sub(r'[^a-z ]',' ',s).split()))
df['key']=df.Player.map(norm);df['by']=df.Born
pl=pd.read_csv('kaggle/players.csv',usecols=['player_id','name','date_of_birth']);pl['dob']=pd.to_datetime(pl.date_of_birth,errors='coerce')
pl['by']=pl.dob.dt.year;pl['key']=pl.name.map(norm);pl=pl.dropna(subset=['by'])
pl=pl[~pl.duplicated(['key','by'],keep=False)]
m=df.merge(pl[['player_id','key','by','dob']],on=['key','by'])
m=m[~m.duplicated(['player_id','year'],keep=False)].copy()
print('FBref player-seasons',len(df),'matched to TM',len(m))
pv=pd.read_csv('kaggle/player_valuations.csv',usecols=['player_id','date','market_value_in_eur']);pv['date']=pd.to_datetime(pv.date);pv=pv.rename(columns={'market_value_in_eur':'v'}).sort_values('date')
def look(off,tol,name):
    L=m[['player_id','year']].reset_index(drop=True);L['t']=pd.to_datetime((L.year-off).astype(str)+'-07-01');L=L.sort_values('t')
    r=pd.merge_asof(L,pv.rename(columns={'date':'t'}),on='t',by='player_id',direction='nearest',tolerance=pd.Timedelta(days=tol))
    return r[['player_id','year','v']].rename(columns={'v':name})
m=m.reset_index(drop=True).merge(look(0,100,'v'),on=['player_id','year'],how='left').merge(look(1,170,'vp'),on=['player_id','year'],how='left')
m['t']=pd.to_datetime(m.year.astype(str)+'-07-01');m['age_']=(m.t-m.dob).dt.days/365.25
m=m[m.v>0];m['y']=np.log(m.v/1e6);m['lprev']=np.log(m.vp/1e6)
print('rows with value',len(m),'with prev',m.vp.notna().sum(),m.groupby('posg').size().to_dict(),'max value',m.v.max()/1e6)

F={
    'Attacker':['npg','npxg','ast','xag','sh','sot','kp','succ','attpen','crspa','fld'],
    'Midfielder':['npg','ast','xag','kp','cmp90','long','attpen','cmp','tklint','recov','ppa'],
    'Defender':['tklw','int','clr','blk','aer','cmp','long','crspa','dpast','recov','onxga90']
    }

C=['age_','min_share','year','c_pl','c_ll','c_sa','c_bl','rank_pct']
mk=lambda:GradientBoostingRegressor(n_estimators=250,max_depth=4,learning_rate=0.06,subsample=0.8,min_samples_leaf=15,random_state=0)
band=lambda v:np.where(v<20,'<20m',np.where(v<60,'20-60m','60m+'))
def stats(a,p,mask=None):
    ape=np.abs(p/a-1);o={'n':int(len(a)),'r2':round(float(r2_score(np.log(a),np.log(p))),3),'med':round(float(np.median(ape)),3),'w30':round(float((ape<=.3).mean()),3)}
    for b in ['<20m','20-60m','60m+']:
        k=band(a)==b;o[b]=round(float(np.median(ape[k])),3) if k.sum()>=8 else None;o['n'+b]=int(k.sum())
    return o
out={};met=[]
os.makedirs('out', exist_ok=True)
for p,f in F.items():
    cols=C+f
    d=m[m.posg==p].dropna(subset=cols+['y']).reset_index(drop=True);X=d[cols];y=d.y
    tr=d.year<=2022;te=(d.year>=2023)&(d.year<=2024);ple=((d.c_pl+d.c_ll)>0).values
    g=mk().fit(X[tr],y[tr]);pt=np.exp(g.predict(X[te]));at=np.exp(y[te]).values;pm=ple[te.values]
    row={'pos':p,'test':stats(at[pm],pt[pm]),'test_all':stats(at,pt)}
    oof=np.zeros(len(d))
    for a,b in GroupKFold(5).split(X,y,d.player_id):oof[b]=mk().fit(X.iloc[a],y.iloc[a]).predict(X.iloc[b])
    row['cv']=stats(np.exp(y[ple]).values,np.exp(oof)[ple]);row['cv_all']=stats(np.exp(y).values,np.exp(oof));row['n']=len(d)
    met.append(row);print(p,row['n'],'\n  test(PL/LL)',row['test'],'\n  test(all leagues)',row['test_all'],'\n  cv(PL/LL)',row['cv'],'\n  cv(all)',row['cv_all'],flush=True)
    g=mk().fit(X,y)

    joblib.dump(
        {'model':g, 'features': cols},
        f'out/{p.lower()}_model.joblib'
    )

    q=X.quantile([.005,.5,.995])

    out[p]={'features':cols,'init':float(g.init_.predict(X.iloc[:1])[0]),'lr':0.06,
    'lo':q.loc[.005].round(3).tolist(),'med':q.loc[.5].round(3).tolist(),'hi':q.loc[.995].round(3).tolist(),
    'imp':dict(zip(cols,g.feature_importances_.round(4).tolist())),'n':len(d),
    'trees':[{'f':t[0].tree_.feature.tolist(),'t':np.round(t[0].tree_.threshold,3).tolist(),'l':t[0].tree_.children_left.tolist(),'r':t[0].tree_.children_right.tolist(),'v':np.round(t[0].tree_.value[:,0,0],4).tolist(),'w':t[0].tree_.weighted_n_node_samples.round(1).tolist()} for t in g.estimators_]}
out['metrics']=met;os.makedirs('out',exist_ok=True);json.dump(out,open('out/model3.json','w'),separators=(',',':'))
print('model3.json MB',round(os.path.getsize('out/model3.json')/1e6,2))