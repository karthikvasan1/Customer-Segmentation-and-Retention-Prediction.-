import pandas as pd, numpy as np, json, warnings
warnings.filterwarnings('ignore')
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
out={}
df=pd.read_pickle('raw.pkl')
df['Invoice']=df['Invoice'].astype(str); df['StockCode']=df['StockCode'].astype(str)
raw=len(df); funnel=[('Raw rows',raw)]
d=df.copy(); d['InvoiceDate']=pd.to_datetime(d['InvoiceDate'])
d=d.drop_duplicates(); funnel.append(('After removing duplicates',len(d)))
d=d.dropna(subset=['Customer ID']); funnel.append(('With a customer ID',len(d)))
d['Customer ID']=d['Customer ID'].astype(int)
d=d[~d['Invoice'].str.startswith('C')]; funnel.append(('Without cancellations',len(d)))
d=d[(d.Quantity>0)&(d.Price>0)]; funnel.append(('Valid quantity and price',len(d)))
d['Description']=d['Description'].fillna('Unknown Product')
d['TotalAmount']=d.Quantity*d.Price
print(funnel)
rev=d.TotalAmount.sum(); orders=d.Invoice.nunique(); cust=d['Customer ID'].nunique()
out['overview']=dict(revenue=rev,orders=orders,customers=cust,aov=rev/orders,products=d.StockCode.nunique(),countries=d.Country.nunique(),
  dateFrom=str(d.InvoiceDate.min().date()),dateTo=str(d.InvoiceDate.max().date()))
out['funnel']=[dict(step=a,rows=int(b)) for a,b in funnel]
d['YM']=d.InvoiceDate.dt.to_period('M').astype(str)
m=d.groupby('YM').agg(revenue=('TotalAmount','sum'),customers=('Customer ID','nunique'),orders=('Invoice','nunique')).reset_index()
out['monthly']=[dict(month=r.YM,revenue=round(r.revenue,2),customers=int(r.customers),orders=int(r.orders)) for r in m.itertuples()]
tp=d.groupby('Description').TotalAmount.sum().nlargest(10)
out['topProducts']=[dict(name=k.strip().title(),revenue=round(v,2)) for k,v in tp.items()]
tc=d.groupby('Country').TotalAmount.sum().nlargest(10)
out['topCountries']=[dict(name=k,revenue=round(v,2)) for k,v in tc.items()]
# RFM
ref=d.InvoiceDate.max()+pd.Timedelta(days=1)
rfm=d.groupby('Customer ID').agg(Recency=('InvoiceDate',lambda x:(ref-x.max()).days),Frequency=('Invoice','nunique'),Monetary=('TotalAmount','sum'))
rfm['R']=pd.qcut(rfm.Recency.rank(method='first'),5,labels=[5,4,3,2,1]).astype(int)
rfm['F']=pd.qcut(rfm.Frequency.rank(method='first'),5,labels=[1,2,3,4,5]).astype(int)
rfm['M']=pd.qcut(rfm.Monetary.rank(method='first'),5,labels=[1,2,3,4,5]).astype(int)
def seg(r,f,m):
    if r>=4 and f>=4 and m>=4: return 'Champions'
    elif r>=3 and f>=4: return 'Loyal Customers'
    elif r>=4 and f>=2: return 'Potential Loyalists'
    elif r==5 and f==1: return 'New Customers'
    elif r<=2 and f>=4 and m>=4: return 'Cannot Lose Them'
    elif r<=2 and f>=3: return 'At Risk'
    elif r<=2 and f<=2: return 'Hibernating'
    else: return 'Lost Customers'
rfm['Segment']=[seg(a,b,c) for a,b,c in zip(rfm.R,rfm.F,rfm.M)]
sr=rfm.groupby('Segment').agg(customers=('Recency','count'),recency=('Recency','mean'),frequency=('Frequency','mean'),monetary=('Monetary','mean'),revenue=('Monetary','sum')).sort_values('revenue',ascending=False)
print(sr)
out['segments']=[dict(name=i,customers=int(r.customers),recency=round(r.recency,1),frequency=round(r.frequency,2),monetary=round(r.monetary,2),revenue=round(r.revenue,2)) for i,r in sr.iterrows()]
# kmeans
Xs=StandardScaler().fit_transform(np.log1p(rfm[['Recency','Frequency','Monetary']]))
sil=[]
for k in range(2,11):
    km=KMeans(n_clusters=k,random_state=42,n_init=10); l=km.fit_predict(Xs)
    sil.append(dict(k=k,inertia=round(float(km.inertia_),1),silhouette=round(float(silhouette_score(Xs,l)),4)))
out['kSearch']=sil; print(sil)
rfm['C']=KMeans(n_clusters=4,random_state=42,n_init=10).fit_predict(Xs)
cp=rfm.groupby('C').agg(recency=('Recency','mean'),frequency=('Frequency','mean'),monetary=('Monetary','mean'),customers=('Recency','count'),revenue=('Monetary','sum'))
print(cp)
# name clusters by profile
names={}
hv=cp.monetary.idxmax(); names[hv]='High-Value Customers'
hib=cp.recency.idxmax(); names[hib]='Hibernating Customers'
rest=[c for c in cp.index if c not in names]
rec=min(rest,key=lambda c:cp.recency[c]); names[rec]='Recent Low-Value Customers'
names[[c for c in rest if c!=rec][0]]='Occasional / At-Risk Customers'
out['clusters']=[dict(name=names[i],customers=int(r.customers),recency=round(r.recency,1),frequency=round(r.frequency,2),monetary=round(r.monetary,2),revenue=round(r.revenue,2)) for i,r in cp.sort_values('revenue',ascending=False).iterrows()]
pca=PCA(2); pc=pca.fit_transform(Xs)
out['pcaVariance']=[round(float(v),4) for v in pca.explained_variance_ratio_]
idx=np.random.RandomState(42).choice(len(rfm),900,replace=False)
out['pca']=[dict(x=round(float(pc[i,0]),3),y=round(float(pc[i,1]),3),c=names[int(rfm.C.iloc[i])]) for i in idx]
# churn
obs=d[(d.InvoiceDate>='2011-01-01')&(d.InvoiceDate<='2011-06-30')]
fut=d[(d.InvoiceDate>='2011-07-01')&(d.InvoiceDate<='2011-09-28')]
refd=pd.Timestamp('2011-06-30')+pd.Timedelta(days=1)
cf=obs.groupby('Customer ID').agg(Recency=('InvoiceDate',lambda x:(refd-x.max()).days),Frequency=('Invoice','nunique'),Monetary=('TotalAmount','sum'),Unique_Products=('StockCode','nunique'),fp=('InvoiceDate','min'),lp=('InvoiceDate','max'))
cf['Customer_Tenure']=(cf.lp-cf.fp).dt.days
cf['Average_Order_Value']=obs.groupby(['Customer ID','Invoice']).TotalAmount.sum().groupby('Customer ID').mean()
fo=fut.groupby('Customer ID').Invoice.nunique()
cf['Churn']=(cf.index.map(fo).fillna(0)==0).astype(int)
feats=['Recency','Frequency','Monetary','Average_Order_Value','Unique_Products','Customer_Tenure']
print(cf.shape, cf.Churn.value_counts().to_dict())
ca=cf.groupby('Churn')[feats].mean().round(2)
print(ca)
out['churn']=dict(customers=len(cf),active=int((cf.Churn==0).sum()),churned=int((cf.Churn==1).sum()),
  byClass=[dict(feature=f,active=float(ca.loc[0,f]),churned=float(ca.loc[1,f])) for f in feats])
X=cf[feats]; y=cf.Churn
Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=0.2,random_state=42,stratify=y)
sc=StandardScaler(); Xtrs=pd.DataFrame(sc.fit_transform(np.log1p(Xtr)),columns=feats,index=Xtr.index); Xtes=pd.DataFrame(sc.transform(np.log1p(Xte)),columns=feats,index=Xte.index)
models={'Logistic Regression':LogisticRegression(max_iter=1000,random_state=42),'Decision Tree':DecisionTreeClassifier(random_state=42),
 'Random Forest':RandomForestClassifier(n_estimators=200,random_state=42,class_weight='balanced'),
 'XGBoost':XGBClassifier(n_estimators=200,max_depth=4,learning_rate=0.05,subsample=0.8,colsample_bytree=0.8,eval_metric='logloss',random_state=42),
 'Tuned XGBoost':XGBClassifier(n_estimators=100,max_depth=5,learning_rate=0.03,subsample=0.9,colsample_bytree=0.7,min_child_weight=3,eval_metric='logloss',random_state=42)}
res=[]
for n,mdl in models.items():
    mdl.fit(Xtrs,ytr); p=mdl.predict(Xtes); pr=mdl.predict_proba(Xtes)[:,1]
    res.append(dict(model=n,accuracy=round(accuracy_score(yte,p),4),precision=round(precision_score(yte,p),4),recall=round(recall_score(yte,p),4),f1=round(f1_score(yte,p),4),rocAuc=round(roc_auc_score(yte,pr),4)))
    print(res[-1])
out['models']=res
best=models['Tuned XGBoost']; p=best.predict(Xtes); pr=best.predict_proba(Xtes)[:,1]
out['confusion']=confusion_matrix(yte,p).tolist(); print(out['confusion'])
out['importance']=sorted([dict(feature=f,importance=round(float(v),4)) for f,v in zip(feats,best.feature_importances_)],key=lambda x:-x['importance'])
print(out['importance'])
def risk(p): return 'High Risk' if p>=0.7 else 'Medium Risk' if p>=0.4 else 'Low Risk'
def strat(r,mon,fr):
    if r=='High Risk': return 'VIP Retention Offer' if mon>=5000 else 'Repeat Purchase Discount' if fr<=2 else 'Exclusive Retention Campaign'
    if r=='Medium Risk': return 'Personalized Discount' if fr<=2 else 'Loyalty Rewards'
    return 'Maintain Relationship'
t=Xte.copy(); t['actual']=yte.values; t['prob']=pr; t['risk']=t.prob.map(risk); t['strategy']=[strat(a,b,c) for a,b,c in zip(t.risk,t.Monetary,t.Frequency)]
print(t.risk.value_counts().to_dict(), t.strategy.value_counts().to_dict())
har=t[t.risk=='High Risk'].Monetary.sum(); print(har, t.Monetary.sum())
out['testSet']=dict(customers=len(t),revenueAtRisk=round(har,2),totalRevenue=round(t.Monetary.sum(),2),
  risk=t.risk.value_counts().to_dict(),strategy=t.strategy.value_counts().to_dict())
out['testCustomers']=[dict(id=int(i),recency=int(r.Recency),frequency=int(r.Frequency),monetary=round(r.Monetary,2),aov=round(r.Average_Order_Value,2),products=int(r.Unique_Products),tenure=int(r.Customer_Tenure),actual=int(r.actual),prob=round(float(r.prob),4)) for i,r in t.iterrows()]
# model export
bst=best.get_booster(); cfg=json.loads(bst.save_config())
bs=cfg['learner']['learner_model_param']['base_score']; print('base_score',bs)
bs=float(str(bs).strip('[]'))
def conv(n):
    if 'leaf' in n: return dict(v=n['leaf'],c=n['cover'])
    ch={c['nodeid']:c for c in n['children']}
    return dict(f=feats.index(n['split']),t=n['split_condition'],y=conv(ch[n['yes']]),n=conv(ch[n['no']]),m=1 if n['missing']==n['yes'] else 0,c=n['cover'])
trees=[conv(json.loads(s)) for s in bst.get_dump(dump_format='json',with_stats=True)]
model=dict(features=feats,mean=sc.mean_.tolist(),scale=sc.scale_.tolist(),baseScore=bs,trees=trees)
json.dump(model,open('out/churn-model.json','w'),separators=(',',':'))
json.dump(out,open('out/insights.json','w'),separators=(',',':'))
# test vectors
tv=[dict(input=[float(v) for v in Xte.iloc[i].values],prob=float(pr[i])) for i in range(12)]
json.dump(tv,open('out/vectors.json','w'))
# margin check
print('margin0',bst.predict(__import__('xgboost').DMatrix(Xtes.iloc[:1]),output_margin=True), pr[0])
# sample csv for upload testing: obs window + a bit
smp=df[(pd.to_datetime(df.InvoiceDate)>='2011-01-01')&(pd.to_datetime(df.InvoiceDate)<='2011-06-30 23:59:59')]
smp.to_csv('out/sample-sales.csv',index=False)
t[['prob']].to_csv('out/expected.csv')
print(len(smp))
