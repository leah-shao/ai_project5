# 实验五：多模态情感分类

## 项目简介
本项目实现了一个多模态情感分类模型，结合文本和图像信息进行三分类（positive, neutral, negative）。

## 环境要求
- Python 3.8+
- PyTorch 1.9+
- 其他依赖见 `requirements.txt`


## 项目结构
```
.
├── data/                    # 原始数据文件夹
├── train.txt               # 训练集标签
├── test_without_label.txt  # 测试集guid
├── requirements.txt        # 环境依赖
├── config.py              # 配置文件
├── data_preprocessing.py  # 数据预处理
├── models.py             # 模型定义
├── train.py             # 训练脚本
├── predict.py           # 预测脚本
├── utils.py            # 工具函数
└── README.md           # 项目说明
```

## 使用方法

### 1. 准备数据
确保数据文件结构如下：
- `data/` 文件夹包含所有图片和文本文件（.jpg 和 .txt）
- `train.txt` 包含训练数据的guid和标签
- `test_without_label.txt` 包含测试数据的guid

### 2. 训练模型
```bash
# 运行完整的训练和消融实验
python train.py
```

### 3. 预测测试集
```bash
# 使用训练好的模型进行预测
python predict.py
```

### 4. 输出
- 模型检查点保存在 `checkpoints/` 文件夹
- 预测结果保存在 `predictions.txt`

也可以直接运行run.sh脚本执行步骤2-4

## 模型架构
1. 文本分支: 使用简单的TextCNN提取文本特征
2. 图像分支: 使用预训练的ResNet18提取图像特征
3. 融合方式: 特征拼接后通过全连接层分类
   
## 参考实现
- TextCNN: [Convolutional Neural Networks for Sentence Classification](https://arxiv.org/abs/1408.5882)
- ResNet: [Deep Residual Learning for Image Recognition](https://arxiv.org/abs/1512.03385)
- 特征融合: Late Fusion策略

## 注意事项
- 首次运行会下载ResNet预训练权重
- 可以根据需要调整config.py中的超参数


## 执行流程

1. **数据准备**: 确保数据文件正确放置
2. **安装依赖**: `pip install -r requirements.txt`
3. **训练模型**: `python train.py`（自动进行消融实验）
4. **预测**: `python predict.py`
5. **结果**: 查看 `predictions.txt` 文件