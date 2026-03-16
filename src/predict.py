import joblib
import pandas as pd

def predict_overload(new_data_path):
    """
    对新的车辆数据进行超载预测
    new_data_path: 新数据的CSV路径
    """
    model = joblib.load("models/overload_rf_model.joblib")
    scaler = joblib.load("models/scaler.joblib")
    data_config = yaml.safe_load(open("data/dataset.yaml", "r"))

    # 加载新数据并预处理（和训练时一致）
    new_df = pd.read_csv(new_data_path)
    for col in data_config["numeric_cols"]:
        new_df[col] = new_df[col].fillna(new_df[col].median())
    for col in data_config["cat_cols"]:
        new_df[col] = new_df[col].fillna("unknown")
        le = joblib.load(f"models/label_encoder_{col}.joblib")  # 需在preprocess中保存encoder
        new_df[col] = le.transform(new_df[col])

    X_new = new_df[data_config["feature_cols"]]
    X_new[data_config["numeric_cols"]] = scaler.transform(X_new[data_config["numeric_cols"]])

    # 预测
    predictions = model.predict(X_new)
    new_df["overload_prediction"] = predictions

    # 保存结果
    new_df.to_csv("results/predictions.csv", index=False)
    print("Predictions saved to results/predictions.csv")
    return predictions

if __name__ == "__main__":
    predict_overload("data/raw/new_vehicle_data.csv")