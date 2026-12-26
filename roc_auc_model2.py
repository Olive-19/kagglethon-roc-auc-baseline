import numpy as np
import pandas as pd
import lightgbm as lgb
from catboost import CatBoostClassifier, Pool
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
from scipy.stats import skew, kurtosis

DATA_PATH = "/kaggle/input/kagglethon-data"
train = pd.read_csv(f"{DATA_PATH}/train.csv")
test = pd.read_csv(f"{DATA_PATH}/test.csv")
sample = pd.read_csv(f"{DATA_PATH}/sample_submission.csv")

def engineer_features(df):
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    
    # Impute NaNs with column medians
    df[numeric_cols] = df[numeric_cols].apply(lambda x: x.fillna(x.median()), axis=0)
    
    df["row_mean"] = df[numeric_cols].mean(axis=1)
    df["row_std"] = df[numeric_cols].std(axis=1)
    df["row_min"] = df[numeric_cols].min(axis=1)
    df["row_max"] = df[numeric_cols].max(axis=1)
    df["row_range"] = df["row_max"] - df["row_min"]
    df["row_sum"] = df[numeric_cols].sum(axis=1)
    df["row_skew"] = df[numeric_cols].apply(skew, axis=1)
    df["row_kurt"] = df[numeric_cols].apply(kurtosis, axis=1)
    
    df["zero_count"] = (df[numeric_cols] == 0).sum(axis=1)
    df["nan_count"] = df[numeric_cols].isna().sum(axis=1)  # Should be 0 after imputation
    
    for c in df.columns:
        if df[c].nunique() < 50:
            freq = df[c].value_counts(normalize=True).to_dict()
            df[f"{c}_freq"] = df[c].map(freq)
            
    return df

y = train["Outage_Risk"]
X = train.drop(columns=["Outage_Risk", "id"])
X_test = test.drop(columns=["id"])
all_data = pd.concat([X, X_test], axis=0).reset_index(drop=True)
all_data = engineer_features(all_data)
X = all_data.iloc[:len(X)]
X_test = all_data.iloc[len(X):]

selector_params = {
    "objective": "binary",
    "metric": "auc",
    "boosting_type": "gbdt",
    "learning_rate": 0.05,
    "num_leaves": 31,
    "feature_fraction": 0.8,
    "verbosity": -1,
    "random_state": 42
}
temp_train = lgb.Dataset(X, label=y)
selector_model = lgb.train(selector_params, temp_train, num_boost_round=100)
importance = pd.DataFrame({
    "feature": X.columns,
    "gain": selector_model.feature_importance(importance_type="gain")
})
cutoff = importance["gain"].quantile(0.20)
bad_features = importance[importance["gain"] <= cutoff]["feature"].tolist()
X = X.drop(columns=bad_features)
X_test = X_test.drop(columns=bad_features)

# Add pairwise interactions for top 10 features
importance = importance.sort_values("gain", ascending=False)
top_features = importance.head(10)["feature"].tolist()
for i in range(len(top_features)):
    for j in range(i + 1, len(top_features)):
        if top_features[i] in X.columns and top_features[j] in X.columns:  # Ensure still present
            col_name = f"{top_features[i]}_x_{top_features[j]}"
            X[col_name] = X[top_features[i]] * X[top_features[j]]
            X_test[col_name] = X_test[top_features[i]] * X_test[top_features[j]]

kf = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)
cat_cols = [c for c in X.columns if X[c].nunique() < 20]

lgb_params = {
    "objective": "binary",
    "metric": "auc",
    "boosting_type": "gbdt",
    "extra_trees": True,
    "learning_rate": 0.01,  # Slightly increased
    "num_leaves": 80,  # Increased for more capacity
    "max_depth": -1,
    "min_data_in_leaf": 40,
    "feature_fraction": 0.7,
    "bagging_fraction": 0.8,
    "bagging_freq": 1,
    "lambda_l1": 3,
    "lambda_l2": 3,
    "path_smooth": 1.0,
    "verbosity": -1,
    "random_state": 42,
    #"device": "gpu"  # Uncomment if GPU available
}
lgb_test_preds = np.zeros(len(X_test))
lgb_oof_preds = np.zeros(len(X))
lgb_scores = []

for fold, (tr_idx, val_idx) in enumerate(kf.split(X, y)):
    X_tr, X_val = X.iloc[tr_idx].copy(), X.iloc[val_idx].copy()
    y_tr, y_val = y.iloc[tr_idx], y.iloc[val_idx]
    
    X_test_fold = X_test.copy()
    for col in cat_cols:
        if col in X_tr.columns:
            target_mean = X_tr.groupby(col)[y.name].mean()
            global_mean = y_tr.mean()
            target_mean = (target_mean * 0.7) + (global_mean * 0.3)
            
            X_tr[f"{col}_enc"] = X_tr[col].map(target_mean).fillna(global_mean)
            X_val[f"{col}_enc"] = X_val[col].map(target_mean).fillna(global_mean)
            X_test_fold[f"{col}_enc"] = X_test_fold[col].map(target_mean).fillna(global_mean)
            
            # Drop original cat after encoding
            X_tr = X_tr.drop(columns=[col])
            X_val = X_val.drop(columns=[col])
            X_test_fold = X_test_fold.drop(columns=[col])
    
    dtrain = lgb.Dataset(X_tr, label=y_tr)
    dval = lgb.Dataset(X_val, label=y_val)
    
    model = lgb.train(
        lgb_params,
        dtrain,
        num_boost_round=10000,
        valid_sets=[dtrain, dval],
        callbacks=[
            lgb.early_stopping(stopping_rounds=300),  # Tighter stopping
            lgb.log_evaluation(period=0)
        ]
    )
    
    val_pred = model.predict(X_val)
    lgb_oof_preds[val_idx] = val_pred
    lgb_scores.append(roc_auc_score(y_val, val_pred))
    lgb_test_preds += model.predict(X_test_fold) / 10

cat_params = {
    "loss_function": "Logloss",
    "eval_metric": "AUC",
    "learning_rate": 0.03,
    "iterations": 4000,  # Increased
    "depth": 6,
    "l2_leaf_reg": 3,
    "random_seed": 42,
    "verbose": False,
    "early_stopping_rounds": 200,
    "allow_writing_files": False,
    #"task_type": "GPU"  # Uncomment if GPU available
}
cat_test_preds = np.zeros(len(X_test))
cat_oof_preds = np.zeros(len(X))
cat_scores = []

for fold, (tr_idx, val_idx) in enumerate(kf.split(X, y)):
    X_tr, X_val = X.iloc[tr_idx], X.iloc[val_idx]
    y_tr, y_val = y.iloc[tr_idx], y.iloc[val_idx]
    
    model = CatBoostClassifier(**cat_params, cat_features=cat_cols)
    model.fit(X_tr, y_tr, eval_set=(X_val, y_val))
    
    val_pred = model.predict_proba(X_val)[:, 1]
    cat_oof_preds[val_idx] = val_pred
    cat_scores.append(roc_auc_score(y_val, val_pred))
    cat_test_preds += model.predict_proba(X_test)[:, 1] / 10

# Dynamic blending weights
mean_lgb_auc = np.mean(lgb_scores)
mean_cat_auc = np.mean(cat_scores)
weight_lgb = mean_lgb_auc / (mean_lgb_auc + mean_cat_auc)

# Blended OOF for evaluation
blended_oof = weight_lgb * lgb_oof_preds + (1 - weight_lgb) * cat_oof_preds
blended_auc = roc_auc_score(y, blended_oof)

final_preds = weight_lgb * lgb_test_preds + (1 - weight_lgb) * cat_test_preds

print(f"LightGBM Mean AUC: {mean_lgb_auc:.5f}")
print(f"CatBoost Mean AUC: {mean_cat_auc:.5f}")
print(f"Blended CV AUC: {blended_auc:.5f}")
print(f"Blending Weights: LGBM {weight_lgb:.3f}, CatBoost {1 - weight_lgb:.3f}")

submission = sample.copy()
submission["Outage_Risk"] = final_preds
submission.to_csv("submission.csv", index=False)