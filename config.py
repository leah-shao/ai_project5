import torch
import os

class Config:
    # 数据路径
    DATA_DIR = "data"
    TRAIN_FILE = "train.txt"
    TEST_FILE = "test_without_label.txt"
    
    # 文本参数
    TEXT_MAX_LEN = 128
    VOCAB_SIZE = 30000
    
    # 图像参数
    IMG_SIZE = 224
    
    # 训练参数
    BATCH_SIZE = 32
    EPOCHS = 10  # 可以调整为5-10以加快训练
    LEARNING_RATE = 1e-4
    NUM_CLASSES = 3
    
    # 模型参数
    TEXT_EMBED_DIM = 256
    IMG_EMBED_DIM = 512
    HIDDEN_DIM = 128
    DROPOUT = 0.3
    
    # 设备
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # 随机种子
    SEED = 42
    
    # 输出路径
    MODEL_SAVE_PATH = "checkpoints/best_multimodal_model.pth"  
    PREDICTIONS_PATH = "predictions.txt"
    
    # 确保目录存在
    def __init__(self):
        os.makedirs("checkpoints", exist_ok=True)