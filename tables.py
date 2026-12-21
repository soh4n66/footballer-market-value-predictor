import re,glob,os,unicodedata,pandas as pd,numpy as np,pyreadr
from difflib import SequenceMatcher
from scipy.optimize import linear_sum_assignment

CM={'eng':'Premier League',
    'esp':'La Liga',
    'ita':'Serie A',
    'ger':'Bundesliga',
    'fra':'Ligue 1'}

T=r'(?:\d{1,2}[:.]\d{2}\s+)?'
p1=re.compile(r'^'+T+r'(.+?)\s+v\s+(.+?)\s+(\d+)-(\d+)(?:\s*\(.*\))?\s*(?:\[.*\])?$')
p2=re.compile(r'^'+T+r'(.+?)\s+(\d+)-(\d+)(?:\s*\([^)]*\))?\s{2,}(.+?)\s*(?:\[.*\])?$')

def parse(f):
    G=[]
    for ln in open(f,encoding='utf-8'):
        s=ln.strip()
        if not s or s[0] in '=#▪' or re.match(r'^(Mon|Tue|Wed|Thu|Fri|Sat|Sun)\b',s) and not re.search(r'\d+-\d+',s.split(' ',4)[-1]): continue
        m=p1.match(ln.strip())
        if m:G.append((m[1].strip(),m[2].strip(),int(m[3]),int(m[4])));continue
        m=p2.match(ln.strip())
        if m:G.append((m[1].strip(),m[4].strip(),int(m[2]),int(m[3])))
    return G

def table(G):
    t={}
    for h,a,x,y in G:
        for tm,gf,ga in ((h,x,y),(a,y,x)):
            r=t.setdefault(tm,[0,0,0,0]);r[0]+=3 if gf>ga else 1 if gf==ga else 0;r[1]+=gf-ga;r[2]+=gf;r[3]+=1
    d=pd.DataFrame(t,index=['pts','gd','gf','p']).T.reset_index().rename(columns={'index':'team'})
    d['ppg']=d.pts/d.p;d['gdpg']=d.gd/d.p;d=d.sort_values(['ppg','gdpg','gf'],ascending=False).reset_index(drop=True);d['rank']=np.arange(1,len(d)+1);return d

def clean(s):
    s=unicodedata.normalize('NFKD',s).encode('ascii','ignore').decode().lower().replace('-',' ').replace('&',' ')
    s=re.sub(r"[^a-z ]",' ',s);stop={'fc','cf','ac','as','sc','afc','rc','ud','cd','sd','club','de','the','calcio','sv','vfl','vfb','tsg','fsv','balompie','hove','albion','hotspur','wanderers','united','utd','city','real','football','sporting','olympique','stade','racing','esporte'}
    return ' '.join(w for w in s.split() if w not in stop) or s

def sim(a,b):
    A,B=clean(a),clean(b);r=SequenceMatcher(None,A,B).ratio()
    ta,tb=A.split(),B.split();bonus=0.4 if any(x[:4]==y[:4] and len(x)>=4 for x in ta for y in tb) else 0
    return r+bonus+(0.3 if A[:3]==B[:3] else 0)

std=list(pyreadr.read_r('data/big5_player_standard.rds').values())[0]
sq=std[std.Season_End_Year>=2018][['Season_End_Year','Comp','Squad']].drop_duplicates()
rows=[];low=[]
for f in sorted(glob.glob('data/ot/*.txt')):
    c,y=os.path.basename(f)[:-4].split('_');y=int(y);comp=CM[c]
    G=parse(f);t=table(G);S=sq[(sq.Season_End_Year==y)&(sq.Comp==comp)].Squad.tolist()
    if not S or len(t)<16:print('skip',c,y,len(t),len(S));continue
    M=np.array([[sim(a,b) for b in S] for a in t.team]);ri,ci=linear_sum_assignment(-M)
    for i,j in zip(ri,ci):
        rows.append((comp,y,S[j],int(t['rank'][i]),len(t),t.team[i]))
        if M[i,j]<0.9:low.append((comp,y,t.team[i],S[j],round(M[i,j],2)))
    if len(G)!=len(t)*(len(t)-1):print('matches',c,y,len(G),'expected',len(t)*(len(t)-1))
R=pd.DataFrame(rows,columns=['Comp','Season_End_Year','Squad','rank','N','src']);R.to_csv('data/league_ranks.csv',index=False)
print(len(R),'ranked squads');print('low-similarity pairs:',len(low));[print(x) for x in low[:40]]
print(R[(R.Season_End_Year==2026)&(R.Comp=='Premier League')].sort_values('rank').head(4)[['Squad','rank']].to_string())