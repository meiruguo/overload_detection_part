import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix,
    mean_absolute_error, mean_squared_error, r2_score
)
import os

def evaluate_model():
    # 1. 加载数据和模型
    X_train, X_test, y_train, y_test = joblib.load("data/processed/split_data.joblib")
    model = joblib.load("models/overload_rf_model.joblib")
    train_config = yaml.safe_load(open("configs/train_config.yaml", "r"))

    # 2. 预测
    y_pred = model.predict(X_test)

    # 3. 评估
    os.makedirs("results", exist_ok=True)
    if train_config["task_type"] == "classification":
        acc = accuracy_score(y_test, y_pred)
        print(f"Test Accuracy: {acc:.4f}")
        print(classification_report(y_test, y_pred))

        # 混淆矩阵
        cm = confusion_matrix(y_test, y_pred)
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
        plt.title("Confusion Matrix")
        plt.xlabel("Predicted")
        plt.ylabel("True")
        plt.savefig("results/confusion_matrix.png")

        # 特征重要性
        feature_importance = model.feature_importances_
        features = X_train.columns
        plt.figure(figsize=(10, 6))
        sns.barplot(x=feature_importance, y=features)
        plt.title("Feature Importance (Random Forest)")
        plt.savefig("results/feature_importance.png")

    elif train_config["task_type"] == "regression":
        mae = mean_absolute_error(y_test, y_pred)
        rmse = mean_squared_error(y_test, y_pred, squared=False)
        r2 = r2_score(y_test, y_pred)
        print(f"MAE: {mae:.4f}, RMSE: {rmse:.4f}, R²: {r2:.4f}")

        # 真实值 vs 预测值散点图
        plt.figure(figsize=(8, 6))
        plt.scatter(y_test, y_pred, alpha=0.5)
        plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], "r--")
        plt.xlabel("True Overload Value")
        plt.ylabel("Predicted Overload Value")
        plt.savefig("results/true_vs_pred.png")

    print("Evaluation results saved to results/")

if __name__ == "__main__":
    evaluate_model()