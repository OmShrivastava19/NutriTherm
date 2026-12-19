"""Run after extraction. Import regenerates all ML input tables and the original models."""
from ml_analysis import *
from sklearn.ensemble import ExtraTreesClassifier,GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.utils.class_weight import compute_sample_weight
from scipy.special import expit
from sklearn.base import clone
from sklearn.metrics import roc_auc_score,average_precision_score
from threadpoolctl import threadpool_limits
threadpool_limits(limits=1)
y=a.target.to_numpy(); groups=a.food.to_numpy()
pred=pd.DataFrame({'Always':np.zeros(len(a))})
for n in ['LR','RF','LR + duration','LR without food']:
 pred[n]=next(v.score.to_numpy() for v in preds if v.dataset.iloc[0]=='Lee LOGO' and v.model.iloc[0]==n)
cols=cat+['contrast']
def scores(tr,te,inner=False):
 X=a[cols]
 pipe=ColumnTransformer([('cats',OneHotEncoder(handle_unknown='ignore',sparse_output=False),cat),('num',StandardScaler(),['contrast'])])
 x=pipe.fit_transform(X.iloc[tr]);z=pipe.transform(X.iloc[te]);t=y[tr]
 def logit():return LogisticRegression(class_weight='balanced',max_iter=2000)
 alg={'Gap':logit(),'Boost':GradientBoostingClassifier(n_estimators=60,max_depth=2,learning_rate=.05,min_samples_leaf=6,random_state=4981)}
 if not inner:
  alg.update({'Extra':ExtraTreesClassifier(n_estimators=300,max_depth=4,min_samples_leaf=5,random_state=4981,class_weight='balanced'),'SVM':SVC(C=1,class_weight='balanced')})
 out={}
 for k,c in alg.items():
  xx,zz=(x[:,[-1]],z[:,[-1]]) if k=='Gap' else (x,z)
  c.fit(xx,t,**({'sample_weight':compute_sample_weight('balanced',t)} if k=='Boost' else {}))
  out[k]=expit(c.decision_function(zz)) if k=='SVM' else c.predict_proba(zz)[:,1]
 return pd.DataFrame(out,index=te)
def splits(idx):
 for tr,te in LeaveOneGroupOut().split(idx,groups=groups[idx]):yield idx[tr],idx[te]
thresholds=[]
for tr,te in splits(np.arange(len(a))):
 assert not set(groups[tr])&set(groups[te])
 p=scores(tr,te)
 for k in p:pred.loc[te,k]=p[k]
 inner=pd.concat([scores(i,j,True) for i,j in splits(tr)]).sort_index()
 assert np.array_equal(inner.index,tr)
 grid=np.arange(10,21)/20
 acc=[np.mean((inner.mean(axis=1).values>=v)==y[tr]) for v in grid]
 cut=grid[np.argmax(acc)]
 thresholds.append([groups[te[0]],cut])
 pred.loc[te,'Nested']=p[['Gap','Boost']].mean(axis=1)
 pred.loc[te,'cut']=cut
pred['Vote']=pred[['LR','RF','Gap','Boost','Extra']].mean(axis=1)
assert not pred.isna().any().any()
save(pd.DataFrame(thresholds,columns=['held_out','threshold']),'threshold_by_fold.csv')
rng=np.random.default_rng(4981)
g,gi=np.unique(groups,return_inverse=True)
W=rng.multinomial(10,[.1]*10,20000)
save(pd.DataFrame(W,columns=g),'bootstrap_weights.csv')
W=np.vstack([np.ones(10),W])
res=[];obs=[];fold=[];datas=[];by={}
names=['accuracy','BA','recall','AUROC','AP']
for k in pred.drop(columns='cut'):
 s=pred[k].values; cut=pred.cut.values if k=='Nested' else np.full(len(a),.5)
 h=(s>=cut).astype(int)
 datas.append(a.assign(model=k,score=s,threshold=cut,prediction=h))
 obs.append(dict(model=k,**metrics(y,s,h)))
 for _,te in splits(np.arange(len(a))):fold.append(dict(model=k,held_out=groups[te[0]],**metrics(y[te],s[te],h[te])))
 # weighted counts per tied score and vegetable, descending
 _,ix=np.unique(-s,return_inverse=True)
 def mat(mask):
  u=np.zeros((10,max(ix)+1));np.add.at(u,(gi,ix),mask);return u
 def count(mask):return W@np.bincount(gi,weights=mask,minlength=10)
 tp=count(h*y);tn=count((1-h)*(1-y));pos=count(y);neg=count(1-y)
 auc=[];ap=[]
 for wgt in np.array_split(W,40):
  pp=wgt@mat(y);nn=wgt@mat(1-y)
  cp=pp.cumsum(1);cn=nn.cumsum(1)
  auc.extend(((cp-pp/2)*nn).sum(1)/(cp[:,-1]*cn[:,-1]))
  ap.extend((pp*cp/np.maximum(cp+cn,1)).sum(1)/cp[:,-1])
 z=np.column_stack([(tp+tn)/(pos+neg),.5*(tp/pos+tn/neg),tp/pos,auc,ap])
 assert np.allclose(z[0],[obs[-1][n] for n in ['accuracy','balanced_accuracy','recall','AUROC','AP']])
 by[k]=z
for k,z in by.items():
 for label,q in [(k,z),(k+' minus Gap',z-by['Gap'])]:
  for n,col in zip(names,q.T):
   lo,hi=np.quantile(col[1:],[.025,.975]);res.append([label,n,col[0],lo,hi])
save(pd.DataFrame(res,columns=['model','metric','estimate','lower','upper']),'ranges.csv')
save(pd.DataFrame(obs),'comparison.csv');save(pd.DataFrame(fold),'folds.csv');save(pd.concat(datas),'held_out.csv')
save(read('pairs.csv').query('not untied'),'ties.csv')
print(pd.DataFrame(obs).round(3).to_string(index=False))
