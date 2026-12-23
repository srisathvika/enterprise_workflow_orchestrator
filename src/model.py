import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix

TARGET='slipped'
EXCLUDE={TARGET,'outcome','split','release_id','issue_key','release_name','release_date','collection','project','k','informative_release','issue_seen_in_train','a4_score','a4_calibrated','a4_kind'}

def train_and_evaluate_random_forest(train_df, test_df):
    if TARGET not in train_df or TARGET not in test_df:
        raise ValueError("Expected binary target column 'slipped' in both train and test splits.")
    features=[c for c in train_df.columns if c not in EXCLUDE and c in test_df.columns and pd.api.types.is_numeric_dtype(train_df[c]) and train_df[c].nunique(dropna=True)>1]
    if not features: raise ValueError('No usable numeric predictor columns after leakage exclusions.')
    Xtr=train_df[features].replace([np.inf,-np.inf],np.nan); Xte=test_df[features].replace([np.inf,-np.inf],np.nan)
    ytr=pd.to_numeric(train_df[TARGET],errors='coerce'); yte=pd.to_numeric(test_df[TARGET],errors='coerce')
    a=ytr.notna(); b=yte.notna(); Xtr,ytr=Xtr.loc[a],ytr.loc[a].astype(int); Xte,yte=Xte.loc[b],yte.loc[b].astype(int)
    if ytr.nunique()!=2 or yte.nunique()!=2: raise ValueError('Both bounded samples must contain both slipped classes. Increase sample limits.')
    if not set(ytr.unique()).issubset({0,1}) or not set(yte.unique()).issubset({0,1}): raise ValueError("'slipped' must contain binary values 0 and 1.")
    model=Pipeline([('imputer',SimpleImputer(strategy='median')),('rf',RandomForestClassifier(n_estimators=150,max_depth=12,min_samples_leaf=3,class_weight='balanced',random_state=42,n_jobs=-1))])
    model.fit(Xtr,ytr); pred=model.predict(Xte); prob=model.predict_proba(Xte)[:,1]
    try: auc=float(roc_auc_score(yte,prob))
    except ValueError: auc=None
    rf=model.named_steps['rf']
    importance=sorted([{'feature':f,'importance':float(v)} for f,v in zip(features,rf.feature_importances_)],key=lambda x:x['importance'],reverse=True)[:10]
    rate=float(np.mean(pred)); level='High' if rate>=.60 else 'Medium' if rate>=.35 else 'Low'
    return {'mode':'trained RandomForestClassifier','target':TARGET,'train_rows_used':len(ytr),'test_rows_used':len(yte),'features_used':features,'algorithm':'150 trees; max_depth=12; class_weight=balanced; random_state=42','metrics':{'accuracy':float(accuracy_score(yte,pred)),'precision':float(precision_score(yte,pred,zero_division=0)),'recall':float(recall_score(yte,pred,zero_division=0)),'f1':float(f1_score(yte,pred,zero_division=0)),'roc_auc':auc,'confusion_matrix_labels_0_1':confusion_matrix(yte,pred,labels=[0,1]).tolist()},'top_feature_importance':importance,'predicted_slip_rate_in_test_sample':rate,'risk_level':level,'warning':'Metrics are from the bounded streamed sample. Risk level is a cohort-level summary, not an individual issue prediction.'}
