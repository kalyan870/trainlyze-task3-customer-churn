from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, precision_score,
    recall_score, f1_score, roc_auc_score, average_precision_score, confusion_matrix,
    RocCurveDisplay, PrecisionRecallDisplay)

ROOT=Path(__file__).resolve().parent
DATA=ROOT/"data"
RESULTS=ROOT/"results"
SOURCE="https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv"

def load_data():
    DATA.mkdir(exist_ok=True)
    path=DATA/"telco.csv"
    if not path.exists(): pd.read_csv(SOURCE).to_csv(path,index=False)
    df=pd.read_csv(path)
    df["TotalCharges"]=pd.to_numeric(df["TotalCharges"],errors="coerce")
    return df

def train(df):
    X=df.drop(columns=["customerID","Churn"])
    y=df.Churn.map({"Yes":1,"No":0})
    Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=.2,stratify=y,random_state=42)
    numeric=X.select_dtypes(include="number").columns.tolist()
    categorical=X.columns.difference(numeric).tolist()
    prep=ColumnTransformer([
        ("numeric",SimpleImputer(strategy="median"),numeric),
        ("category",Pipeline([("impute",SimpleImputer(strategy="most_frequent")),
          ("encode",OneHotEncoder(handle_unknown="ignore"))]),categorical)])
    model=Pipeline([("prepare",prep),("forest",RandomForestClassifier(
        n_estimators=100,random_state=42,bootstrap=True,oob_score=True,n_jobs=1))])
    model.fit(Xtr,ytr)
    return model,Xtr,Xte,ytr,yte

def evaluate(model,Xte,yte):
    p=model.predict_proba(Xte)[:,1]
    pred=(p>=.5).astype(int)
    cm=confusion_matrix(yte,pred,labels=[0,1])
    metrics={"accuracy":accuracy_score(yte,pred),"balanced_accuracy":balanced_accuracy_score(yte,pred),
      "precision":precision_score(yte,pred,zero_division=0),"recall":recall_score(yte,pred,zero_division=0),
      "f1":f1_score(yte,pred,zero_division=0),"roc_auc":roc_auc_score(yte,p),
      "average_precision":average_precision_score(yte,p),"oob_accuracy":model.named_steps["forest"].oob_score_,
      "test_rows":len(yte),"threshold":.5,"confusion_matrix":cm.tolist()}
    names=model.named_steps["prepare"].get_feature_names_out()
    importance=pd.DataFrame({"feature":[n.split("__",1)[-1] for n in names],
      "importance":model.named_steps["forest"].feature_importances_}).sort_values("importance",ascending=False)
    return metrics,importance,p,pred

def predict_churn(profiles,model=None):
    """Return churn probabilities for records with the training feature columns."""
    if model is None: model=joblib.load(RESULTS/"churn_forest.joblib")
    frame=pd.DataFrame([profiles] if isinstance(profiles,dict) else profiles)
    expected=list(model.feature_names_in_)
    if set(frame.columns)!=set(expected): raise ValueError("Provide the complete set of customer features")
    probabilities=model.predict_proba(frame[expected])[:,1]
    return pd.DataFrame({"churn_probability":probabilities,
       "predicted_churn":np.where(probabilities>=.5,"Yes","No")})

def save_results(df,model,Xte,yte):
    RESULTS.mkdir(exist_ok=True)
    metrics,importance,p,pred=evaluate(model,Xte,yte)
    metrics.update(rows=len(df),churn_count=int((df.Churn=="Yes").sum()),
        missing_total_charges=int(df.TotalCharges.isna().sum()))
    (RESULTS/"metrics.json").write_text(json.dumps(metrics,indent=2))
    importance.to_csv(RESULTS/"feature_importance.csv",index=False)
    pd.DataFrame({"actual":yte.to_numpy(),"probability":p,"predicted":pred}).to_csv(RESULTS/"test_predictions.csv",index=False)
    joblib.dump(model,RESULTS/"churn_forest.joblib")
    df.drop(columns="customerID").sample(30,random_state=42).to_csv(DATA/"telco_sample.csv",index=False)
    sns.set_theme(style="whitegrid")
    fig,ax=plt.subplots(figsize=(6,4))
    df.Churn.value_counts().reindex(["No","Yes"]).plot.bar(ax=ax,rot=0,color=["#427b99","#a64363"])
    ax.set(title="Observed customer churn",ylabel="Customers")
    for c in ax.containers: ax.bar_label(c)
    fig.tight_layout();fig.savefig(RESULTS/"class_balance.png",dpi=150);plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,6))
    importance.head(15).iloc[::-1].plot.barh(x="feature",y="importance",legend=False,ax=ax,color="#427b99")
    ax.set(title="Top 15 encoded features",xlabel="Mean decrease in Gini impurity",ylabel="")
    fig.tight_layout();fig.savefig(RESULTS/"feature_importance.png",dpi=150);plt.close(fig)
    fig,ax=plt.subplots(figsize=(5,4))
    sns.heatmap(metrics["confusion_matrix"],annot=True,fmt="d",cmap="Blues",
       xticklabels=["Stay","Churn"],yticklabels=["Stay","Churn"],ax=ax)
    ax.set(title="Held-out confusion matrix",xlabel="Predicted",ylabel="Actual")
    fig.tight_layout();fig.savefig(RESULTS/"confusion_matrix.png",dpi=150);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(10,4))
    RocCurveDisplay.from_predictions(yte,p,ax=axes[0],name="Random Forest")
    PrecisionRecallDisplay.from_predictions(yte,p,ax=axes[1],name="Random Forest")
    fig.tight_layout();fig.savefig(RESULTS/"roc_pr.png",dpi=150);plt.close(fig)
    return metrics,importance

if __name__=="__main__":
    df=load_data()
    model,Xtr,Xte,ytr,yte=train(df)
    metrics,importance=save_results(df,model,Xte,yte)
    print(json.dumps(metrics,indent=2))
    print(predict_churn(Xte.iloc[:3].to_dict("records"),model))
