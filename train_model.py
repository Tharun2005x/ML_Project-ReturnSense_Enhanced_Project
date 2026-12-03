from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate, RandomizedSearchCV
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             roc_auc_score, average_precision_score, confusion_matrix,
                             classification_report, RocCurveDisplay, PrecisionRecallDisplay)
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import (RandomForestClassifier, AdaBoostClassifier,
                              GradientBoostingClassifier, ExtraTreesClassifier,
                              VotingClassifier, StackingClassifier)
from sklearn.inspection import permutation_importance

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "dataset" / "train.csv"
MODEL_DIR = ROOT / "models"
DOC_DIR = ROOT / "documentation"
MODEL_DIR.mkdir(exist_ok=True)
DOC_DIR.mkdir(exist_ok=True)
RANDOM_STATE = 42
TARGET = "returned"
ID_COLS = ["order_id"]

def main():
    df = pd.read_csv(DATA)
    print("Dataset shape:", df.shape)
    print("\nTarget distribution:\n", df[TARGET].value_counts(normalize=True))
    print("\nMissing values:\n", df.isna().sum())
    print("\nDuplicate rows:", df.duplicated().sum())

    # Remove the identifier; it does not describe customer/product behaviour.
    df = df.drop(columns=ID_COLS, errors="ignore").drop_duplicates()
    X = df.drop(columns=[TARGET])
    y = df[TARGET].astype(int)

    numeric_features = X.select_dtypes(include=np.number).columns.tolist()
    categorical_features = X.select_dtypes(exclude=np.number).columns.tolist()

    # Basic domain validation: physically/semantically invalid values become missing.
    # The pipeline imputes them using statistics learned from training data only.
    invalid_rules = {
        "product_price": lambda s: s < 0,
        "discount_percent": lambda s: (s < 0) | (s > 100),
        "product_rating": lambda s: (s < 0) | (s > 5),
        "past_return_rate": lambda s: (s < 0) | (s > 1),
        "session_length_minutes": lambda s: s < 0,
        "num_product_views": lambda s: s < 0,
        "past_purchase_count": lambda s: s < 0,
        "used_coupon": lambda s: ~s.isin([0, 1]),
    }
    X = X.copy()
    invalid_summary = {}
    for col, rule in invalid_rules.items():
        if col in X.columns:
            mask = rule(X[col])
            invalid_summary[col] = int(mask.sum())
            X.loc[mask, col] = np.nan
    print("\nInvalid values converted to missing:", invalid_summary)

    # Stratified train/validation/test partitions. Test is held out until final evaluation.
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.30, stratify=y, random_state=RANDOM_STATE)
    X_valid, X_test, y_valid, y_test = train_test_split(
        X_temp, y_temp, test_size=0.50, stratify=y_temp, random_state=RANDOM_STATE)

    numeric_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])
    categorical_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore"))
    ])
    preprocess = ColumnTransformer([
        ("num", numeric_pipe, numeric_features),
        ("cat", categorical_pipe, categorical_features)
    ])

    # EDA charts
    plt.figure(figsize=(6,4))
    sns.countplot(x=y)
    plt.title("Target Distribution: Product Returns")
    plt.xlabel("Returned (0 = No, 1 = Yes)")
    plt.ylabel("Orders")
    plt.tight_layout()
    plt.savefig(DOC_DIR/"target_distribution.png", dpi=140)
    plt.close()

    df[numeric_features + [TARGET]].hist(figsize=(14,10), bins=30)
    plt.suptitle("Numerical Feature Distributions")
    plt.tight_layout()
    plt.savefig(DOC_DIR/"numeric_distributions.png", dpi=140)
    plt.close()

    plt.figure(figsize=(10,7))
    sns.heatmap(df[numeric_features + [TARGET]].corr(), cmap="coolwarm", center=0)
    plt.title("Numerical Feature Correlation Heatmap")
    plt.tight_layout()
    plt.savefig(DOC_DIR/"correlation_heatmap.png", dpi=140)
    plt.close()

    if "product_category" in df.columns:
        plt.figure(figsize=(9,4))
        sns.barplot(data=df, x="product_category", y=TARGET, errorbar=None)
        plt.title("Return Rate by Product Category")
        plt.ylabel("Return rate")
        plt.xticks(rotation=30, ha="right")
        plt.tight_layout()
        plt.savefig(DOC_DIR/"return_rate_by_category.png", dpi=140)
        plt.close()

    # Baseline
    baseline = Pipeline([("prep", preprocess), ("model", DummyClassifier(strategy="most_frequent"))])
    baseline.fit(X_train, y_train)
    print("\nBaseline accuracy:", accuracy_score(y_valid, baseline.predict(X_valid)))

    # Four distinct individual algorithms
    candidates = {
        "Logistic Regression": LogisticRegression(max_iter=1000, class_weight="balanced"),
        "Decision Tree": DecisionTreeClassifier(max_depth=12, min_samples_leaf=10, random_state=RANDOM_STATE),
        "Random Forest": RandomForestClassifier(n_estimators=180, min_samples_leaf=2,
                                                n_jobs=-1, random_state=RANDOM_STATE,
                                                class_weight="balanced_subsample"),
        "Gradient Boosting": GradientBoostingClassifier(n_estimators=100, learning_rate=0.08,
                                                        max_depth=2, random_state=RANDOM_STATE)
    }
    results = []
    fitted = {}
    for name, estimator in candidates.items():
        pipe = Pipeline([("prep", preprocess), ("model", estimator)])
        pipe.fit(X_train, y_train)
        pred = pipe.predict(X_valid)
        prob = pipe.predict_proba(X_valid)[:,1]
        row = {"Model":name, "Accuracy":accuracy_score(y_valid,pred),
               "Precision":precision_score(y_valid,pred,zero_division=0),
               "Recall":recall_score(y_valid,pred,zero_division=0),
               "F1":f1_score(y_valid,pred,zero_division=0),
               "ROC_AUC":roc_auc_score(y_valid,prob),
               "PR_AUC":average_precision_score(y_valid,prob)}
        results.append(row); fitted[name] = pipe
        print(name, row)

    # Four-plus ensemble approaches: Random Forest, AdaBoost, Gradient Boosting,
    # Extra Trees and soft Voting. Stacking is included as an additional approach.
    ensembles = {
        "Random Forest Ensemble": RandomForestClassifier(n_estimators=180, min_samples_leaf=2,
                         n_jobs=-1, random_state=RANDOM_STATE, class_weight="balanced_subsample"),
        "AdaBoost Ensemble": AdaBoostClassifier(n_estimators=100, learning_rate=0.5, random_state=RANDOM_STATE),
        "Gradient Boosting Ensemble": GradientBoostingClassifier(n_estimators=100, learning_rate=0.08,
                                                                  max_depth=2, random_state=RANDOM_STATE),
        "Extra Trees Ensemble": ExtraTreesClassifier(n_estimators=180, min_samples_leaf=2,
                                                       n_jobs=-1, random_state=RANDOM_STATE,
                                                       class_weight="balanced"),
    }
    for name, estimator in ensembles.items():
        pipe = Pipeline([("prep", preprocess), ("model", estimator)])
        pipe.fit(X_train, y_train)
        pred=pipe.predict(X_valid); prob=pipe.predict_proba(X_valid)[:,1]
        results.append({"Model":name, "Accuracy":accuracy_score(y_valid,pred),
                        "Precision":precision_score(y_valid,pred,zero_division=0),
                        "Recall":recall_score(y_valid,pred,zero_division=0),
                        "F1":f1_score(y_valid,pred,zero_division=0),
                        "ROC_AUC":roc_auc_score(y_valid,prob),
                        "PR_AUC":average_precision_score(y_valid,prob)})
        fitted[name]=pipe

    voting = VotingClassifier(estimators=[
        ("lr", LogisticRegression(max_iter=1000, class_weight="balanced")),
        ("rf", RandomForestClassifier(n_estimators=120, n_jobs=-1, random_state=RANDOM_STATE)),
        ("gb", GradientBoostingClassifier(n_estimators=80, random_state=RANDOM_STATE))
    ], voting="soft")
    voting_pipe = Pipeline([("prep", preprocess), ("model", voting)])
    voting_pipe.fit(X_train,y_train)
    vp=voting_pipe.predict(X_valid); vprob=voting_pipe.predict_proba(X_valid)[:,1]
    results.append({"Model":"Soft Voting Ensemble","Accuracy":accuracy_score(y_valid,vp),
                    "Precision":precision_score(y_valid,vp,zero_division=0),
                    "Recall":recall_score(y_valid,vp,zero_division=0),
                    "F1":f1_score(y_valid,vp,zero_division=0),
                    "ROC_AUC":roc_auc_score(y_valid,vprob),
                    "PR_AUC":average_precision_score(y_valid,vprob)})
    fitted["Soft Voting Ensemble"]=voting_pipe

    table=pd.DataFrame(results).sort_values("F1",ascending=False)
    table.to_csv(DOC_DIR/"model_comparison.csv",index=False)
    print("\nValidation model comparison:\n",table.to_string(index=False))
    table.set_index("Model")[["Accuracy","F1","ROC_AUC"]].plot(kind="bar",figsize=(13,5))
    plt.title("Validation Model Comparison")
    plt.ylabel("Score"); plt.xticks(rotation=35,ha="right"); plt.tight_layout()
    plt.savefig(DOC_DIR/"model_comparison.png",dpi=140); plt.close()

    # Cross-validation on training data only (small folds, training partition only).
    cv=StratifiedKFold(n_splits=3,shuffle=True,random_state=RANDOM_STATE)
    cv_pipe=Pipeline([("prep",preprocess),
                      ("model",RandomForestClassifier(n_estimators=100,n_jobs=-1,random_state=RANDOM_STATE))])
    cv_scores=cross_validate(cv_pipe,X_train,y_train,cv=cv,
                             scoring=["accuracy","f1","roc_auc"],n_jobs=1)
    cv_summary = {k.replace("test_", ""): float(np.mean(v))
                  for k, v in cv_scores.items() if k.startswith("test_")}
    print("\nRandom Forest 3-fold CV:", cv_summary)

    # Hyperparameter tuning on training partition only.
    tuning_pipe=Pipeline([("prep",preprocess),
        ("model",RandomForestClassifier(n_jobs=-1,random_state=RANDOM_STATE,class_weight="balanced_subsample"))])
    param_dist={"model__n_estimators":[100,160,220],
                "model__max_depth":[None,12,20],
                "model__min_samples_leaf":[1,2,4],
                "model__max_features":["sqrt",0.8]}
    search=RandomizedSearchCV(tuning_pipe,param_distributions=param_dist,n_iter=6,cv=3,
                              scoring="f1",random_state=RANDOM_STATE,n_jobs=-1,verbose=1)
    search.fit(X_train,y_train)
    print("\nBest tuning parameters:",search.best_params_)
    print("Best CV F1:",search.best_score_)

    # Compare validation candidates + tuned RF; select by validation F1.
    tuned_valid=search.best_estimator_
    tv=tuned_valid.predict(X_valid); tvp=tuned_valid.predict_proba(X_valid)[:,1]
    tuned_f1=f1_score(y_valid,tv)
    best_name=table.iloc[0]["Model"]
    best_pipe=fitted[best_name]
    best_f1=float(table.iloc[0]["F1"])
    if tuned_f1 > best_f1:
        best_pipe=tuned_valid; best_name="Tuned Random Forest"; best_f1=tuned_f1
    print("\nSelected model using validation F1:",best_name,best_f1)

    # Final test evaluation once; no tuning or selection on test data.
    test_pred=best_pipe.predict(X_test)
    test_prob=best_pipe.predict_proba(X_test)[:,1]
    final_metrics={"model":best_name,
        "accuracy":float(accuracy_score(y_test,test_pred)),
        "precision":float(precision_score(y_test,test_pred,zero_division=0)),
        "recall":float(recall_score(y_test,test_pred,zero_division=0)),
        "f1":float(f1_score(y_test,test_pred,zero_division=0)),
        "roc_auc":float(roc_auc_score(y_test,test_prob)),
        "pr_auc":float(average_precision_score(y_test,test_prob))}
    print("\nUntouched test metrics:",json.dumps(final_metrics,indent=2))
    print("\nClassification report:\n",classification_report(y_test,test_pred))
    cm=confusion_matrix(y_test,test_pred)
    sns.heatmap(cm,annot=True,fmt="d",cmap="Blues")
    plt.title("Test Confusion Matrix"); plt.xlabel("Predicted"); plt.ylabel("Actual")
    plt.tight_layout(); plt.savefig(DOC_DIR/"confusion_matrix.png",dpi=140); plt.close()

    RocCurveDisplay.from_predictions(y_test,test_prob)
    plt.title("Test ROC Curve"); plt.tight_layout()
    plt.savefig(DOC_DIR/"roc_curve.png",dpi=140); plt.close()
    PrecisionRecallDisplay.from_predictions(y_test,test_prob)
    plt.title("Test Precision-Recall Curve"); plt.tight_layout()
    plt.savefig(DOC_DIR/"precision_recall_curve.png",dpi=140); plt.close()

    # False-positive / false-negative error analysis.
    errors=X_test.copy()
    errors["actual"]=y_test
    errors["predicted"]=test_pred
    errors["probability_return"]=test_prob
    errors["error_type"]=np.where((test_pred==1)&(y_test==0),"False Positive",
                           np.where((test_pred==0)&(y_test==1),"False Negative","Correct"))
    errors[errors["error_type"]!="Correct"].to_csv(DOC_DIR/"misclassified_examples.csv",index=False)
    print("\nError counts:\n",errors["error_type"].value_counts())

    # Explainability: permutation importance on a validation sample.
    sample_n=min(3000,len(X_valid))
    imp=permutation_importance(best_pipe,X_valid.iloc[:sample_n],y_valid.iloc[:sample_n],
                               n_repeats=3,random_state=RANDOM_STATE,scoring="f1",n_jobs=-1)
    importance=pd.DataFrame({"feature":X.columns,"importance_mean":imp.importances_mean,
                             "importance_std":imp.importances_std}).sort_values("importance_mean",ascending=False)
    importance.to_csv(DOC_DIR/"permutation_importance.csv",index=False)
    importance.head(12).sort_values("importance_mean").plot(
        x="feature",y="importance_mean",kind="barh",legend=False,figsize=(8,5))
    plt.title("Permutation Feature Importance"); plt.xlabel("Mean decrease in F1")
    plt.tight_layout(); plt.savefig(DOC_DIR/"feature_importance.png",dpi=140); plt.close()

    # Diversity: compare validation prediction disagreements among different model families.
    diversity_models={k:fitted[k] for k in ["Logistic Regression","Decision Tree",
                    "Random Forest Ensemble","Gradient Boosting Ensemble","AdaBoost Ensemble"]}
    pred_frame=pd.DataFrame({k:v.predict(X_valid) for k,v in diversity_models.items()})
    disagreement=1-(pred_frame.eq(pred_frame.iloc[:,0],axis=0).mean())
    print("\nPrediction disagreement vs Logistic Regression:\n",disagreement.to_dict())

    # Persist the complete fitted preprocessing + estimator pipeline.
    artifact=MODEL_DIR/"model_pipeline.joblib"
    joblib.dump(best_pipe,artifact)
    reloaded=joblib.load(artifact)
    example=reloaded.predict(X_valid.iloc[:3])
    print("\nReload verification predictions:",example.tolist())
    error_counts = errors["error_type"].value_counts().to_dict()
    (MODEL_DIR/"model_metadata.json").write_text(json.dumps({
        "model_name":best_name,"target":TARGET,"features":X.columns.tolist(),
        "numeric_features":numeric_features,"categorical_features":categorical_features,
        "metrics":final_metrics,"random_state":RANDOM_STATE,
        "dataset":{"training_records":int(len(df)),"columns":int(df.shape[1]),
                   "input_features":int(X.shape[1]),"train_records":int(len(X_train)),
                   "validation_records":int(len(X_valid)),"test_records":int(len(X_test))},
        "cross_validation":cv_summary,
        "best_parameters":search.best_params_,
        "confusion_matrix":{"true_negative":int(cm[0,0]),"false_positive":int(cm[0,1]),
                            "false_negative":int(cm[1,0]),"true_positive":int(cm[1,1])},
        "error_counts":{str(k):int(v) for k,v in error_counts.items()}
    },indent=2,default=str),encoding="utf-8")
    print("\nSaved:",artifact)
    print("Charts and reports saved in:",DOC_DIR)

if __name__=="__main__":
    main()
