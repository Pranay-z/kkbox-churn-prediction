import os
import json
import time
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import mlflow
import mlflow.xgboost
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (roc_auc_score, f1_score, precision_score,recall_score, confusion_matrix, RocCurveDisplay)
from xgboost import XGBClassifier
warnings.filterwarnings('ignore')

CONFIG = {
    "raw_dir"              : r"C:\Users\prana\OneDrive\Desktop\kkbox-churn\data\raw",
    "processed_dir"        : "data/processed",
    "models_dir"           : "models",
    "train_file"           : "train.csv",
    "members_file"         : "members_v3.csv",
    "transactions_file"    : "transactions_v2.csv",
    "user_logs_file"       : "user_logs.csv",
    "chunksize"            : 500_000,
    "cutoff_int"           : 20170228,
    "target"               : "is_churn",
    "test_size"            : 0.30,
    "val_size"             : 0.50,
    "random_state"         : 42,
    "n_estimators"         : 300,
    "max_depth"            : 6,
    "learning_rate"        : 0.05,
    "subsample"            : 0.8,
    "colsample_bytree"     : 0.8,
    "early_stopping_rounds": 30,
    "mlflow_tracking_uri"  : "sqlite:///C:/Users/prana/OneDrive/Desktop/kkbox-churn/mlflow.db",
    "mlflow_experiment"    : "kkbox-churn-prediction",
}

def ingest(cfg):
    print("\n Data Ingestion")
    cutoff = cfg['cutoff_int']

    train = pd.read_csv(os.path.join(cfg['raw_dir'], cfg['train_file']))
    print(f"  train: {train.shape}")
    members = pd.read_csv(os.path.join(cfg['raw_dir'], cfg['members_file']))
    print(f"  members: {members.shape}")
    print(f"  transactions : loading in chunks (cutoff={cutoff})...")
    trans_chunks = []
    for chunk in pd.read_csv(os.path.join(cfg['raw_dir'], cfg['transactions_file']),chunksize=cfg['chunksize']):
        chunk = chunk[chunk['transaction_date'] <= cutoff]
        if chunk.empty:
            continue
        trans_chunks.append(chunk)

    transactions = pd.concat(trans_chunks, ignore_index=True)
    print(f"  transactions : {transactions.shape} (cutoff filtered)")
    print(f"  user_logs    : loading in chunks (cutoff={cutoff})...")
    log_chunks = []
    for chunk in pd.read_csv(os.path.join(cfg['raw_dir'], cfg['user_logs_file']),chunksize=cfg['chunksize']):
        chunk = chunk[chunk['date'] <= cutoff]
        if chunk.empty:
            continue
        agg = chunk.groupby('msno').agg(
            total_listening_days = ('date', 'count'),
            avg_songs_played= ('num_100', 'mean'),
            avg_secs_listened= ('total_secs', 'mean'),
            avg_unique_songs= ('num_unq', 'mean'),
            avg_skipped_songs= ('num_25', 'mean')
        ).reset_index()
        log_chunks.append(agg)
    user_logs = pd.concat(log_chunks).groupby('msno').mean().reset_index()
    print(f"user_logs : {user_logs.shape} (cutoff filtered)")
    return train, members, transactions, user_logs

def preprocess(train, members, transactions, user_logs):
    print("\n Preprocessing")
    ref_date = pd.Timestamp('2017-03-01')
    members = members.copy()
    members['bd'] = members['bd'].astype(float)
    members.loc[members['bd'] <= 0,'bd'] = np.nan
    members.loc[members['bd'] > 100,'bd'] = np.nan
    members['bd'].fillna(members['bd'].median(), inplace=True)
    members['gender'].fillna('unknown', inplace=True)
    members['registration_init_time'] = pd.to_datetime(members['registration_init_time'].astype(str),format='%Y%m%d', errors='coerce')
    members['tenure_days'] = (ref_date - members['registration_init_time']).dt.days
    members.drop(columns=['registration_init_time'], inplace=True)

    transactions = transactions.copy()
    transactions['transaction_date'] = pd.to_datetime(transactions['transaction_date'].astype(str),format='%Y%m%d', errors='coerce')
    transactions['membership_expire_date'] = pd.to_datetime(transactions['membership_expire_date'].astype(str),format='%Y%m%d',errors='coerce')
    transactions['days_until_expiry'] = (transactions['membership_expire_date'] - ref_date).dt.days
    transactions['actual_amount_paid'] = (transactions['actual_amount_paid'].clip(lower=0))
    transactions['got_discount'] = (transactions['actual_amount_paid'] < transactions['plan_list_price']).astype(int)

    transactions_agg = transactions.groupby('msno').agg(
        num_transactions= ('transaction_date', 'count'),
        avg_plan_days= ('payment_plan_days', 'mean'),
        total_amount_paid= ('actual_amount_paid', 'sum'),
        avg_amount_paid= ('actual_amount_paid', 'mean'),
        is_auto_renew= ('is_auto_renew', 'mean'),
        ever_cancelled= ('is_cancel', 'max'),
        cancel_count= ('is_cancel', 'sum'),
        got_discount= ('got_discount', 'max'),
        days_until_expiry= ('days_until_expiry', 'mean'),
        latest_payment_method = ('payment_method_id', 'last')).reset_index()

    user_logs = user_logs.copy()
    for col in ['avg_songs_played', 'avg_secs_listened','avg_unique_songs', 'avg_skipped_songs']:
        if col in user_logs.columns:
            user_logs[col] = user_logs[col].clip(lower=0)
    total = (user_logs['avg_songs_played'] + user_logs['avg_skipped_songs']).replace(0, np.nan)
    user_logs['avg_completion_rate'] = (user_logs['avg_songs_played'] / total).fillna(0)

    df = train.copy()
    df = df.merge(members,      on='msno', how='left')
    df = df.merge(transactions_agg, on='msno', how='left')
    df = df.merge(user_logs,      on='msno', how='left')

    for col in df.select_dtypes(include=[np.number]).columns:
        df[col].fillna(df[col].median(), inplace=True)
    for col in df.select_dtypes(include='object').columns:
        if col != 'msno':
            df[col].fillna('unknown', inplace=True)
            df[col] = LabelEncoder().fit_transform(df[col].astype(str))

    print(f"  Done — shape: {df.shape}")
    return df

def build_features(df):
    print("\nFeature Engineering")
    df = df.copy()

    df['tenure_bucket'] = pd.cut(df['tenure_days'],bins=[0, 180, 365, 730, 1460, 99999],labels=[0, 1, 2, 3, 4]).astype("Int64")
    df['is_new_customer']   = (df['tenure_days'] < 180).astype(int)
    df['is_loyal_customer'] = (df['tenure_days'] > 730).astype(int)

    df['engagement_score'] = (df['total_listening_days'] * df['avg_secs_listened']).fillna(0)
    max_score = df['engagement_score'].max()
    if max_score > 0:
        df['engagement_score'] /= max_score
    df['is_low_engagement'] = (
        df['engagement_score'] < df['engagement_score'].quantile(0.25)
    ).astype(int)
    df['high_completion'] = (df['avg_completion_rate'] > 0.7).astype(int)

    df['is_high_value'] = (df['total_amount_paid'] > df['total_amount_paid'].quantile(0.75)).astype(int)
    df['expiry_risk']     = (df['days_until_expiry'] < 30).astype(int)
    df['already_expired'] = (df['days_until_expiry'] < 0).astype(int)
    df['cancel_rate']     = (df['cancel_count'] / df['num_transactions'].replace(0, np.nan)).fillna(0)
    df['loyal_and_engaged'] = ((df['is_loyal_customer'] == 1) &(df['is_low_engagement'] == 0)).astype(int)
    df['revenue_per_day'] = (df['total_amount_paid'] /df['total_listening_days'].replace(0, np.nan)).fillna(0)

    df.drop(columns=['msno'], inplace=True, errors='ignore')
    print(f"  Done — shape: {df.shape}")
    return df

def train_model(df, cfg):
    print("\nModel Training")

    target = cfg['target']
    X = df.drop(columns=[target])
    y = df[target]

    X_train, X_temp, y_train, y_temp = train_test_split(X, y,test_size = cfg['test_size'],random_state = cfg['random_state'],stratify     = y
    )
    X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp,test_size= cfg['val_size'],random_state = cfg['random_state'],
        stratify     = y_temp
    )
    print(f"  Train:{X_train.shape[0]:,} Val:{X_val.shape[0]:,} "
          f"Test:{X_test.shape[0]:,}")

    scale_pos_weight = (y_train == 0).sum() / (y_train == 1).sum()
    print(f"  scale_pos_weight: {scale_pos_weight:.2f}")

    from sklearn.ensemble import RandomForestClassifier
    rf = RandomForestClassifier(n_estimators=50, max_depth=5,random_state=42, n_jobs=-1)
    rf.fit(X_train, y_train)
    top = pd.Series(rf.feature_importances_,index=X_train.columns).sort_values(ascending=False)
    print(f"\n  Top 5 features (leakage check):")
    print(top.head(5).to_string())
    if top.iloc[0] > 0.4:
        print(f"  Warning: possible leakage in '{top.index[0]}'")
    else:
        print(f"No obvious leakage detected")

    mlflow.set_tracking_uri(cfg['mlflow_tracking_uri'])
    mlflow.set_experiment(cfg['mlflow_experiment'])

    with mlflow.start_run(run_name="XGBoost_noleak"):
        params = {
            "n_estimators"    : cfg['n_estimators'],
            "max_depth"       : cfg['max_depth'],
            "learning_rate"   : cfg['learning_rate'],
            "subsample"       : cfg['subsample'],
            "colsample_bytree": cfg['colsample_bytree'],
            "scale_pos_weight": round(float(scale_pos_weight), 2),
        }
        mlflow.log_params(params)
        mlflow.log_param("cutoff_int", cfg['cutoff_int'])

        model = XGBClassifier(
            **params,
            eval_metric           = 'auc',
            early_stopping_rounds = cfg['early_stopping_rounds'],
            random_state          = cfg['random_state'],
            n_jobs                = -1
        )
        model.fit(X_train, y_train,eval_set = [(X_val, y_val)],verbose  = 50)

        val_proba  = model.predict_proba(X_val)[:, 1]
        thresholds = np.arange(0.1, 0.9, 0.05)
        f1_scores  = [
            f1_score(y_val, (val_proba >= t).astype(int))
            for t in thresholds
        ]
        best_threshold = float(thresholds[np.argmax(f1_scores)])

        test_proba = model.predict_proba(X_test)[:, 1]
        test_preds = (test_proba >= best_threshold).astype(int)
        test_auc   = roc_auc_score(y_test, test_proba)
        test_f1    = f1_score(y_test, test_preds)
        test_rec   = recall_score(y_test, test_preds)
        test_prec  = precision_score(y_test, test_preds)

        mlflow.log_metric("test_auc_roc",   test_auc)
        mlflow.log_metric("test_f1",        test_f1)
        mlflow.log_metric("test_recall",    test_rec)
        mlflow.log_metric("test_precision", test_prec)
        mlflow.log_metric("best_threshold", best_threshold)
        mlflow.xgboost.log_model(model, artifact_path="model")

        print(f"\n  AUC-ROC  : {test_auc:.4f}")
        print(f"  F1       : {test_f1:.4f}")
        print(f"  Recall   : {test_rec:.4f}")
        print(f"  Precision: {test_prec:.4f}")
        print(f"  Threshold: {best_threshold:.2f}")

    os.makedirs(cfg['models_dir'], exist_ok=True)
    joblib.dump(model,os.path.join(cfg['models_dir'], 'xgb_churn_model.pkl'))
    joblib.dump(best_threshold,os.path.join(cfg['models_dir'], 'best_threshold.pkl'))
    joblib.dump(X_train.columns.tolist(),os.path.join(cfg['models_dir'], 'feature_names.pkl'))

    results = {
        "test_auc_roc"    : round(test_auc, 4),
        "test_f1"         : round(test_f1, 4),
        "test_recall"     : round(test_rec, 4),
        "test_precision"  : round(test_prec, 4),
        "best_threshold"  : round(best_threshold, 2),
        "scale_pos_weight": round(float(scale_pos_weight), 2),
        "n_features"      : X_train.shape[1],
        "cutoff_int"      : cfg['cutoff_int'],
    }
    with open(os.path.join(cfg['models_dir'], 'results.json'), 'w') as f:
        json.dump(results, f, indent=2)
    return model, best_threshold, test_auc, X_test, y_test

if __name__ == "__main__":
    start = time.time()

    print("\n" + "="*55)
    print("   KKBOX churn Predection Pipeline")
    train, members, transactions, user_logs = ingest(CONFIG)
    df = preprocess(train, members, transactions, user_logs)
    df = build_features(df)
    os.makedirs(CONFIG['processed_dir'], exist_ok=True)
    df.to_csv(os.path.join(CONFIG['processed_dir'], 'features_df.csv'),index=False)
    print(f"\n  Features saved data/processed/features_df.csv")

    model, threshold, auc, X_test, y_test = train_model(df, CONFIG)

    print(f"   Test AUC-ROC : {auc:.4f}")
    print(f"   Threshold    : {threshold:.2f}")
    print(f"   Model saved  to models/xgb_churn_model.pkl")
    print("="*55 + "\n")