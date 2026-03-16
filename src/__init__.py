# -*- coding: utf-8 -*-
"""
超载车辆检测项目核心模块
核心功能：数据预处理、模型训练、评估、预测
"""

# 版本信息
__version__ = "1.0.0"
__author__ = "Your Name"

# 导出核心函数/类，方便外部调用（如 from src import train_model）
from .data_preprocessing import load_config, load_raw_data, preprocess_data
from .train import train_model, load_train_config
from .evaluate import evaluate_model
from .predict import predict_overload

# 初始化日志配置（可选，如需统一日志格式）
import logging

# 设置日志格式
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    handlers=[
        logging.FileHandler("src/logs/overload_detection.log", encoding="utf-8"),
        logging.StreamHandler()
    ]
)

# 创建日志目录（首次运行时）
import os
os.makedirs("src/logs", exist_ok=True)

# 定义模块级日志器
logger = logging.getLogger(__name__)
logger.info("超载车辆检测模块初始化完成")