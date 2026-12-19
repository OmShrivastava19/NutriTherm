"""Reproduce exploratory group-held-out reversal classification (no retention-derived features)."""
from pathlib import Path
from itertools import combinations
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.metrics import (confusion_matrix, accuracy_score, balanced_accuracy_score,
                             precision_score, recall_score, f1_score, average_precision_score, roc_auc_score)
P=Path(__file__).resolve().parent
def read(name): return pd.read_csv(P/name)
def save(df,name): df.to_csv(P/name,index=False)
# Lee Table 1 (doi:10.1007/s10068-017-0281-1); table takes precedence over contradictory prose.
times={'Broccoli':[5,1,10,2],'Chard':[5,1,10,3],'Mallow':[5,1,10,2],
'Potato':[20,5,20,3],'Sweet potato':[20,5,20,3],'Carrot':[12,3,15,4],
'Crown daisy':[5,1,10,1],'Perilla leaf':[5,1,10,1],'Spinach':[5,1,10,3],'Zucchini':[12,3,15,4]}
methods=['Boil','Blanch','Steam','Microwave']
lee_meta=pd.DataFrame([(f,m,t) for f,ts in times.items() for m,t in zip(methods,ts)],columns=['food','method','minutes'])
save(lee_meta,'lee_duration.csv')
# Lisciani Table 1: directly reported fresh-weight ratios, not dry-solid yields.
min_meta=pd.DataFrame([
('Romanesche zucchini','Steam',30,.9),('Romanesche zucchini','Microwave',13,.8),('Romanesche zucchini','Grill',16,.4),
('Dark green zucchini','Steam',30,.9),('Dark green zucchini','Microwave',14,.9),('Dark green zucchini','Grill',20,.5),
('Eggplant','Microwave',16,.9),('Eggplant','Grill',14,.6),('Potato','Steam',25,1.),('Potato','Microwave',20,.8)],
columns=['food','method','minutes','fresh_yield'])
save(min_meta,'mineral_independent_metadata.csv')
mapping={'Boiled':'Boil','Blanched':'Blanch','Steamed':'Steam','Microwaved':'Microwave'}
lee=read('Lee.csv')
long=[]
for _,r in lee.iterrows():
 for a in ['C','K','alpha','beta']:
  long.append(dict(food=r.food,method=mapping.get(r.method,r.method),analyte=a,C=r[a],TR=r[a+'_TR']))
lee=pd.DataFrame(long)
def pairify(df,study,meta=None):
 df=df.copy(); df.C=pd.to_numeric(df.C,errors='coerce');df.TR=pd.to_numeric(df.TR,errors='coerce')
 df=df[df.method!='Raw'].dropna(subset=['C','TR'])
 if meta is not None: df=df.merge(meta,on=['food','method'],how='left',validate='many_to_one')
 out=[]
 for (food,a),g in df.groupby(['food','analyte']):
  for x,y in combinations(g.itertuples(index=False),2):
   if x.C==y.C or x.TR==y.TR: continue
   hi,lo=(x,y) if x.C>y.C else (y,x)
   row=dict(study=study,food=food,analyte=str(a),high_method=hi.method,low_method=lo.method,
            C_high=hi.C,C_low=lo.C,TR_high=hi.TR,TR_low=lo.TR,
            contrast=(hi.C-lo.C)/(hi.C+lo.C),target=int(hi.TR<lo.TR))
   if hasattr(hi,'minutes'): row.update(duration_high=np.log1p(hi.minutes),duration_low=np.log1p(lo.minutes))
   if hasattr(hi,'fresh_yield'): row.update(log_fresh_yield_ratio=np.log(hi.fresh_yield/lo.fresh_yield))
   out.append(row)
 return pd.DataFrame(out)
a=pairify(lee,'Lee',lee_meta)
d=read('dietz.csv')
dmeta=d[d.method!='Raw'][['food','method']].drop_duplicates().assign(minutes=30)
# Duration is 30 min in each treatment; external duration sensitivity is intentionally not fitted/tested due to protocol extrapolation.
b=pairify(d,'Dietz',dmeta)
w=read('wu.csv').assign(food='Broccoli'); w.analyte='flavonoid_'+w.analyte.astype(str)
w=pairify(w,'Wu')
f=read('folate.csv').assign(analyte='folate'); f=pairify(f,'Lucia')
m=pairify(read('minerals.csv').replace({'analyte':{'K':'potassium'}}),'Lisciani',min_meta)
assert (len(a),a.target.sum(),a.food.nunique())==(197,34,10)
assert (len(m),m.target.sum(),m.food.nunique())==(58,12,4)
assert (len(b),b.target.sum())==(5,1)
cat=['food','analyte','high_method','low_method']
def model(kind,extra=(),use_food=True):
 cats=cat if use_food else cat[1:]
 nums=['contrast']+list(extra)
 cols=cats+nums
 assert not set(cols)&{'TR_high','TR_low','target','yield_implied'}
 prep=ColumnTransformer([('cat',OneHotEncoder(handle_unknown='ignore'),cats),('num',StandardScaler(),nums)],remainder='drop')
 estimator=(LogisticRegression(C=1,class_weight='balanced',max_iter=2000,random_state=4981)
   if kind=='LR' else RandomForestClassifier(n_estimators=300,max_depth=3,min_samples_leaf=5,max_features=0.7,class_weight='balanced',random_state=4981,n_jobs=1))
 return make_pipeline(prep,estimator),cols
def metrics(y,p,pred):
 tn,fp,fn,tp=confusion_matrix(y,pred,labels=[0,1]).ravel()
 return dict(n=len(y),positives=int(sum(y)),TN=tn,FP=fp,FN=fn,TP=tp,accuracy=accuracy_score(y,pred),
  balanced_accuracy=(balanced_accuracy_score(y,pred) if len(set(y))==2 else np.nan),
  precision=precision_score(y,pred,zero_division=0),recall=(recall_score(y,pred,zero_division=0) if sum(y) else np.nan),
  specificity=tn/(tn+fp) if tn+fp else np.nan,F1=(f1_score(y,pred,zero_division=0) if sum(y) else np.nan),
  AP=(average_precision_score(y,p) if len(set(y))==2 else np.nan),AUROC=(roc_auc_score(y,p) if len(set(y))==2 else np.nan))
specs=[('Majority',None,(),True),('LR','LR',(),True),('RF','RF',(),True),
 ('LR + duration','LR',('duration_high','duration_low'),True),('LR without food','LR',(),False)]
mspecs=[('Majority',None,(),True),('LR','LR',(),True),('LR + duration','LR',('duration_high','duration_low'),True),
 ('LR + duration + fresh yield','LR',('duration_high','duration_low','log_fresh_yield_ratio'),True)]
rows=[]; preds=[]; folds=[]
def grouped(df,spec,dataset):
 for name,kind,extra,food in spec:
  p=np.zeros(len(df))
  for tr,te in LeaveOneGroupOut().split(df,df.target,groups=df.food):
   assert not set(df.food.iloc[tr])&set(df.food.iloc[te])
   if kind:
    clf,cols=model(kind,extra,food); clf.fit(df.iloc[tr][cols],df.target.iloc[tr]); p[te]=clf.predict_proba(df.iloc[te][cols])[:,1]
   else: p[te]=0.0
   y=df.target.iloc[te]; pred=(p[te]>=.5).astype(int) if kind else np.zeros(len(te),int)
   folds.append(dict(dataset=dataset,model=name,held_out=df.food.iloc[te[0]],**metrics(y,p[te],pred)))
  pred=(p>=.5).astype(int) if kind else np.zeros(len(df),int)
  rows.append(dict(dataset=dataset,model=name,**metrics(df.target,p,pred)))
  preds.append(df.assign(dataset=dataset,model=name,score=p,predicted=pred))
grouped(a,specs,'Lee LOGO')
grouped(m,mspecs,'Lisciani LOGO')
# Fixed fits on all Lee; external studies never enter fitting or preprocessing.
for dataset,ext in [('Dietz beta',b[b.analyte=='beta']),('Dietz alpha carotene (OOD)',b[b.analyte!='beta']),('Wu (OOD)',w),('Lucia (OOD)',f),('Lisciani (OOD)',m)]:
 for name,kind,extra,food in specs[:3]:
  if kind:
   clf,cols=model(kind,extra,food);clf.fit(a[cols],a.target);p=clf.predict_proba(ext[cols])[:,1]; pred=(p>=.5).astype(int)
  else:p=np.zeros(len(ext));pred=np.zeros(len(ext),int)
  rows.append(dict(dataset=dataset,model=name,**metrics(ext.target,p,pred)))
  preds.append(ext.assign(dataset=dataset,model=name,score=p,predicted=pred))
# Deterministic comparator: only when measured mass basis matches concentration.
# Spinach has ambiguous concentration basis, so the printed retention target is NOT an independent reference.
s=read('spinach.csv')
long=[]
for _,r in s.iterrows():
 for nutrient in ['Na','P','K']:
  long.append(dict(food='Spinach',analyte=nutrient,method=r.method,C=r[nutrient],TR=r[nutrient+'_TR'],mass=r.mass_g))
s=pd.DataFrame(long);sp=[]
for a1,g in s.groupby('analyte'):
 for x,y in combinations(g[g.method!='Raw'].itertuples(),2):
  if x.C==y.C or x.TR==y.TR:continue
  hi,lo=(x,y) if x.C>y.C else (y,x)
  sp.append(dict(analyte=a1,high_method=hi.method,low_method=lo.method,C_high=hi.C,C_low=lo.C,
    Y_high=hi.mass/500,Y_low=lo.mass/500,printed_reversal=int(hi.TR<lo.TR),
    conditional_mass_balance_reversal=int(hi.C*hi.mass<lo.C*lo.mass)))
save(pd.DataFrame(sp),'ml_mass_balance_diagnostic.csv')
assert sum(q['conditional_mass_balance_reversal'] for q in sp)==4
save(pd.concat([a,b,w,f,m],ignore_index=True),'ml_pair_features_and_labels.csv')
save(pd.DataFrame(rows),'ml_metrics.csv');save(pd.DataFrame(folds),'ml_fold_metrics.csv');save(pd.concat(preds,ignore_index=True),'ml_predictions.csv')
print(pd.DataFrame(rows).round(3).to_string(index=False))
