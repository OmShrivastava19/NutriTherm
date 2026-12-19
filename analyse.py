from pathlib import Path
import itertools as it, numpy as np,pandas as pd,matplotlib.pyplot as plt
from scipy.stats import kendalltau
import os
os.chdir(Path(__file__).resolve().parent)
s=pd.read_csv('source.csv',na_values='ND')
d=pd.read_csv('Lee.csv',na_values='ND').set_index(['food','method'])
v=s.pivot(index=['food','method'],columns='field',values='value')
pd.testing.assert_frame_equal(d,v.loc[d.index,d.columns],check_names=False)
letters=s.set_index(['food','method','field']).letters
data=[]
A=['C','K','alpha','beta']
for (f,m),r in d.iterrows():
 for a in A:
  if m!='Raw' and pd.notna(r[a]):
   c,t,c0=r[a],r[a+'_TR'],d.loc[(f,'Raw'),a]
   l,u=((t-.005)*(c0-.005)/(100*(c+.005)),(t+.005)*(c0+.005)/(100*(c-.005))) if c else (np.nan,np.nan)
   data.append([f,m,a,c,t,c0,l,u,letters[f,m,a],letters[f,m,a+'_TR']])
D=pd.DataFrame(data,columns='food method analyte C TR C0 L U cl tl'.split())
D['ratio']=100*D.C/D.C0
D['yield_implied']=D.TR/D.ratio
D.to_csv('endpoints.csv',index=False)
B=D.groupby(['food','method']).agg(L=('L','max'),U=('U','min'))
B['expansion']=100*(np.maximum(1,np.sqrt(B.L/B.U))-1)
B.to_csv('compatibility.csv')
print('expansions',[(e,sum(B.expansion<=e)) for e in (0,1,5)],B.nlargest(2,'expansion'))
print('opposite',sum((D.ratio>100)&(D.TR<100)),sum((D.ratio<100)&(D.TR>100)))
pairs=[];leaders=[]
def status(i,j):
 if not hasattr(i,'cl'):return '-'
 return ''.join(k for k,x,y in [('C',i.cl,j.cl),('T',i.tl,j.tl)] if set(x).isdisjoint(y)) or 'neither'
for study,g in [('Lee',D),('Wu',pd.read_csv('wu.csv').assign(food='Broccoli')),('Lucia',pd.read_csv('folate.csv').assign(analyte='Folate')),('Lisciani',pd.read_csv('minerals.csv')),('Dietz',pd.read_csv('dietz.csv'))]:
 for (f,a),z in g[g.method!='Raw'].groupby(['food','analyte']):
  for i,j in it.combinations(z.itertuples(),2):
   c,t=round(i.C-j.C,6),round(i.TR-j.TR,6)
   pairs.append([study,f,a,i.method,j.method,c,t,c*t!=0,c*t<0,status(i,j)])
  i,j=z.loc[z.C.idxmax()],z.loc[z.TR.idxmax()]
  uq=sum(z.C==i.C)==sum(z.TR==j.TR)==1
  leaders.append([study,f,a,uq,uq and i.method!=j.method,i.method if uq else '-',j.method if uq else '-',round(j.TR-i.TR,6) if uq else np.nan,status(i,j) if uq else '-',kendalltau(z.C,z.TR).statistic])
p=pd.DataFrame(pairs,columns='study food analyte first second dc dt untied reversal separated'.split())
q=pd.DataFrame(leaders,columns='study food analyte unique changed concentration retention gap separated tau'.split())
p.to_csv('pairs.csv',index=False);q.to_csv('leaders.csv',index=False)
print(p.groupby('study')[['untied','reversal']].sum(),q.groupby('study')[['unique','changed']].sum())
P=p[(p.study=='Lee')&p.untied];Q=q[q.study=='Lee']
print(P.groupby('analyte').reversal.agg(['sum','size']),Q.groupby('analyte').agg({'unique':'sum','changed':'sum','tau':'median'}),Q.tau.median())
print(Q[Q.changed].to_string(index=False),P[P.reversal].separated.value_counts())
print(p[(p.study=='Lisciani')&p.reversal].to_string(index=False))
for h in [0,1,2,5,10,15]:
 t=P[P.dt.abs()>=h];print(h,len(t),t.reversal.sum(),sum(Q.changed&(Q.gap>=h)))
for t in [P[(P.dt.abs()>.01)&(P.dc.abs()>.01)],P[~P.food.isin(['Carrot','Potato'])],P[~((P.food=='Chard')&(P.analyte=='C'))]]:
 print(len(t),t.reversal.sum())
for e in [0,1,5]:
 good=set(B[B.expansion<=e].index)
 t=P[[ (r.food,r.first) in good and (r.food,r.second) in good for r in P.itertuples()]]
 print(e,len(t),t.reversal.sum())
rng=np.random.default_rng(4981)
for t,y in [(P,'reversal'),(Q[Q.unique],'changed')]:
 a=t.groupby('food')[y].agg(['sum','size']).to_numpy()
 b=a[rng.integers(10,size=(20000,10))].sum(axis=1)
 h=a.sum(axis=0)-a
 print(y,np.percentile(b[:,0]/b[:,1],[2.5,97.5]),(a[:,0]/a[:,1]).mean(),(h[:,0]/h[:,1]).min(),(h[:,0]/h[:,1]).max())
r=pd.read_csv('solar.csv')
r['H']=r.cooked_mg_100g/r.food.map(r[r.method=='Solar'].set_index('food').cooked_mg_100g)
assert np.allclose(r.H,r.threshold)
r['lower']=r.H*.95/1.05;r['upper']=r.H*1.05/.95
r['grams']=80*r.H
r[r.method!='Solar'].to_csv('thresholds.csv',index=False)
print(r[r.method=='Microwave'][['H','lower','upper','grams']])
assert (len(P),P.reversal.sum(),Q.unique.sum(),Q.changed.sum())==(197,34,33,10)
joint=[]
for r0 in P[P.reversal & (P.separated=='CT')].itertuples():
 e=max(B.loc[(r0.food,k),'expansion'] for k in [r0.first,r0.second])
 joint.append([r0.food,r0.analyte,r0.first,r0.second,r0.dc,r0.dt,e])
J=pd.DataFrame(joint,columns='food analyte first second dc dt max_expansion'.split())
print(J);J.to_csv('screen.csv',index=False)
plt.rcParams.update({'pdf.fonttype':42,'font.size':10,'font.family':'DejaVu Sans'})
plt.rcParams['ps.fonttype']=42
fig,ax=plt.subplots(figsize=(7,4.45))
for i,f in enumerate(sorted(D.food.unique())):
 for j,a in enumerate(A):
  t=P[(P.food==f)&(P.analyte==a)]
  u=Q[(Q.food==f)&(Q.analyte==a)]
  n=t.reversal.sum()
  label=str(n)+'/'+str(len(t)) if len(t) else 'ND'
  if len(u):label+=(' *' if u.changed.iloc[0] else ' †' if not u.unique.iloc[0] else '')
  ax.add_patch(plt.Rectangle((j-.5,i-.5),1,1,facecolor=['#e6f2f2','#a6d6d2','#408383','#154866'][n] if len(t) else '#eeeeee',ec='white',lw=1.6))
  ax.text(j,i,label,ha='center',va='center',color='white' if n>=2 else '#142e3b',weight='bold' if '*' in label else 'normal')
ax.set(xlim=(-.5,3.5),ylim=(9.5,-.5),xticks=range(4),xticklabels=['Vitamin C','Vitamin K','α-Tocopherol','β-Carotene'],yticks=range(10),yticklabels=sorted(D.food.unique()))
ax.xaxis.tick_top();ax.tick_params(length=0,pad=6);ax.spines[:].set_visible(False)
def save(n):
 if n!=1:fig.tight_layout(pad=.45)
 for ext in ['png','pdf','eps']:fig.savefig('Fig'+str(n)+'.'+ext,dpi=600)
from matplotlib.patches import Patch
fig.tight_layout(rect=[0,.085,1,1])
fig.legend(handles=[Patch(facecolor=c,label=str(n)) for n,c in enumerate(['#e6f2f2','#a6d6d2','#408383','#154866'])],loc='lower center',ncol=4,title='Reversed pairs per series',frameon=False,fontsize=9,title_fontsize=9)
save(1)
fig,ax=plt.subplots(figsize=(7,2.95))
for i,(st,name) in enumerate(zip(['Lee','Wu','Lucia','Lisciani','Dietz'],['Vitamins and β-carotene [16]','Broccoli flavonoids [17]','Folate [18]','Minerals, dry basis [19]','Carotenes [20]'])):
 for j,(t,x,y) in enumerate([(p,'untied','reversal'),(q,'unique','changed')]):
  h=t[t.study==st];a,b=h[y].sum(),h[x].sum();z=100*a/b
  ax.scatter(z,i+j*.32,s=52,marker=['o','s'][j],facecolor=['#136671','#ad481e'][j],label=['Pairs','Leaders'][j] if i==0 else None)
  ax.text(z+1.25,i+j*.32,f'{a}/{b}',va='center',fontsize=9)
ax.set(xlim=(-1,40),ylim=(4.65,-.36),yticks=np.arange(5)+.16,yticklabels=['Vitamins and β-carotene [16]','Broccoli flavonoids [17]','Folate [18]','Minerals, dry basis [19]','Carotenes [20]'],xlabel='Disagreement (%)')
ax.spines[['top','right','left']].set_visible(False);ax.tick_params(axis='y',length=0);ax.legend(frameon=False,loc='center right',fontsize=9);save(4)
# Additional publication checks. Compare rounded displays only after computing full ratios.
assert len(s)==400 and len(D)==136 and len(B)==40
assert P[P.reversal].separated.value_counts().to_dict()=={'neither':17,'C':9,'T':3,'CT':5}
assert sum(Q.changed & (Q.separated=='CT'))==1
assert sum(J.max_expansion<=1)==sum(J.max_expansion<=5)==2
assert np.isclose(Q.loc[Q.changed,'gap'].median(),5.655)
assert sum((D.ratio>100)&(D.TR<100))==31
assert np.isclose(Q.tau.median(),2/3)
assert [sum(B.expansion<=e) for e in (0,1,5)]==[4,24,38]
assert (Q.groupby('food').size()>0).sum()==10
assert P.groupby('food').reversal.sum().min()>0
for st,n,k,m,l in [('Wu',24,0,8,0),('Lucia',2,0,2,0),('Lisciani',58,12,27,5),('Dietz',5,1,5,1)]:
 a=p[p.study==st];b=q[q.study==st]
 assert (a.untied.sum(),a.reversal.sum(),b.unique.sum(),b.changed.sum())==(n,k,m,l)
z=D[(D.food=='Sweet potato')&(D.analyte=='alpha')].set_index('method')
i,j=z.loc['Microwaved'],z.loc['Steamed']
print('Sweet potato: concentration increase %, relative retention decrease %, break-even and implied ratios',100*(i.C/j.C-1),100*(1-i.TR/j.TR),j.C/i.C,i.yield_implied/j.yield_implied)
print('All publication checks passed.')
# Concentration groupings, dry-basis minerals
minerals=pd.read_csv('minerals.csv').set_index(['food','analyte','method'])
z=p[(p.study=='Lisciani')&p.reversal].copy()
for col in ['first','second']:
 z[col+'_letters']=[minerals.loc[(r.food,r.analyte,getattr(r,col)),'letters'] for r in z.itertuples()]
z['C_disjoint']=[set(i).isdisjoint(j) for i,j in zip(z.first_letters,z.second_letters)]
z['TR_test']='Unavailable'
assert len(z)==12 and z.C_disjoint.sum()==0
z.to_csv('mineral_screen.csv',index=False)
# Diagnostic only: the two readings of the published spinach columns are alternatives.
spin=pd.read_csv('spinach.csv')
rows=[]
for a in ['Na','P','K']:
 for _,r in spin.iloc[1:].iterrows():
  y=r.mass_g/spin.mass_g.iloc[0];ratio=100*r[a]/spin[a].iloc[0];t=r[a+'_TR']
  rows.append([a,r.method,r[a],t,y,ratio,ratio*y,abs(t-ratio),abs(t-ratio*y)])
w=pd.DataFrame(rows,columns='analyte method printed_C printed_TR yield_ratio ratio TR_if_fresh gap_ratio gap_fresh'.split())
w.to_csv('spinach_check.csv',index=False)
print(w.round(3).to_string(index=False))
print('median absolute gaps',w[['gap_ratio','gap_fresh']].median())
for c in ['printed_TR','TR_if_fresh']:
 print(c,sum((i.printed_C-j.printed_C)*(getattr(i,c)-getattr(j,c))<0 for _,t in w.groupby('analyte') for i,j in it.combinations(t.itertuples(),2)))
# Compatibility by tolerance
sens=[]
for e in [0,.1,.25,.5,1,2,3,4,5,10,15,25,50]:
 ok=set(B[B.expansion<=e].index)
 t=P[[(r.food,r.first) in ok and (r.food,r.second) in ok for r in P.itertuples()]]
 sens.append([e,len(ok),len(t),t.reversal.sum(),sum(t.reversal&(t.separated=='CT'))])
pd.DataFrame(sens,columns='tolerance_pct compatible eligible reversed both_disjoint'.split()).to_csv('sensitivity.csv',index=False)
fig,ax=plt.subplots(figsize=(7,2.55))
x=np.sort(B.expansion.values)
ax.step(np.r_[0,x,50],np.r_[0,np.arange(1,41),40],where='post',color='#126575',lw=2)
for e,y,dx,dy in [(0,4,.13,-1),(1,24,.15,-3),(5,38,.12,-4.2)]:
 ax.scatter(e,y,s=32,c='#a34017',zorder=4)
 ax.text(e+dx,y+dy,f'{e}%   {y}/40',fontsize=9)
ax.set(xlim=(-.12,6.3),ylim=(0,42),yticks=range(0,41,10),xlabel='Allowed interval expansion (%)',ylabel='Compatible groups')
ax.spines[['right','top']].set_visible(False)
save(2)
fig,axs=plt.subplots(1,2,figsize=(7,2.5))
z=D[(D.food=='Sweet potato')&(D.analyte=='alpha')].set_index('method').loc[['Microwaved','Steamed']]
for ax,col,letter,label,limit in zip(axs,['C','TR'],['cl','tl'],['a   Concentration (mg/kg)','b   True retention (%)'],[8.6,130]):
 bars=ax.bar([0,1],z[col],color=['#196777','#b55022'],width=.57)
 ax.set(xticks=[0,1],xticklabels=['Microwave','Steam'],ylim=(0,limit))
 ax.set_title(label,fontsize=10,loc='left',weight='bold')
 ax.spines[['top','right']].set_visible(False)
 ax.bar_label(bars,labels=[f'{v:.2f}  {l}' for v,l in zip(z[col],z[letter])],padding=3,fontsize=10)
save(3)
assert (np.allclose(w.gap_ratio.median(),.041164,atol=.00001) and round(w.gap_fresh.median(),2)==21.39)
print('All additional checks passed.')
