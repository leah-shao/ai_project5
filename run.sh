#!/bin/bash

# 实验五多模态情感分类项目运行脚本

echo "Step 1: 安装依赖"
pip install -r requirements.txt

echo "Step 2: 训练模型（包含消融实验）"
python train.py

echo "Step 3: 在测试集上进行预测"
python predict.py

echo "完成！预测结果保存在 predictions.txt"