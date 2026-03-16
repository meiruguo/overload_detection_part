import yaml
import joblib
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from data_preprocessing import load_config, load_raw_data, preprocess_data
import os

def load_train_config(config_path="configs/train_config.yaml"):
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)

def train_model():
    # 1. 加载配置
    data_config = load_config()
    train_config = load_train_config()

    # 2. 加载并预处理数据
    raw_df = load_raw_data(data_config["raw_data_path"])
    X_train, X_test, y_train, y_test, scaler = preprocess_data(raw_df, data_config)

    # 3. 初始化模型
    if train_config["task_type"] == "classification":
        model = RandomForestClassifier(
            n_estimators=train_config["n_estimators"],
            max_depth=train_config["max_depth"],
            min_samples_split=train_config["min_samples_split"],
            random_state=42,
            n_jobs=-1
        )
    elif train_config["task_type"] == "regression":
        model = RandomForestRegressor(
            n_estimators=train_config["n_estimators"],
            max_depth=train_config["max_depth"],
            min_samples_split=train_config["min_samples_split"],
            random_state=42,
            n_jobs=-1
        )
    else:
        raise ValueError("task_type must be 'classification' or 'regression'")

    # 4. 训练模型
    model.fit(X_train, y_train)
    print("Model training completed.")

    # 5. 保存模型和预处理工具
    os.makedirs("models", exist_ok=True)
    joblib.dump(model, "models/overload_rf_model.joblib")
    joblib.dump(scaler, "models/scaler.joblib")
    joblib.dump((X_train, X_test, y_train, y_test), "data/processed/split_data.joblib")
    print("Model and preprocess tools saved to models/ and data/processed/")

if __name__ == "__main__":
    train_model()