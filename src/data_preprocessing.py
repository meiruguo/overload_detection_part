import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
import yaml

def load_config(config_path="data/dataset.yaml"):
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)

def load_raw_data(raw_path):
    """加载原始超载车辆数据（CSV示例）"""
    return pd.read_csv(raw_path)

def preprocess_data(df, config):
    """
    数据预处理：
    - 处理缺失值
    - 类别特征编码
    - 特征标准化
    - 划分训练/测试集
    """
    # 1. 处理缺失值
    df = df.dropna(subset=[config["label_col"]])  # 标签列不能空
    for col in config["numeric_cols"]:
        df[col] = df[col].fillna(df[col].median())
    for col in config["cat_cols"]:
        df[col] = df[col].fillna("unknown")

    # 2. 类别特征编码
    le = LabelEncoder()
    for col in config["cat_cols"]:
        df[col] = le.fit_transform(df[col])

    # 3. 划分特征和标签
    X = df[config["feature_cols"]]
    y = df[config["label_col"]]

    # 4. 训练集/测试集划分
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=config["test_size"], random_state=42, stratify=y
    )

    # 5. 数值特征标准化
    scaler = StandardScaler()
    X_train[config["numeric_cols"]] = scaler.fit_transform(X_train[config["numeric_cols"]])
    X_test[config["numeric_cols"]] = scaler.transform(X_test[config["numeric_cols"]])

    return X_train, X_test, y_train, y_test, scaler