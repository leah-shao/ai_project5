import torch
import pandas as pd
from tqdm import tqdm
import os

from config import Config
from data_preprocessing import create_test_loader
from models import MultiModalModel
from utils import load_checkpoint

def predict(config):
    """预测测试集"""
    print("Loading model and data...")
    
    # 加载模型
    model = MultiModalModel(config)
    model = model.to(config.DEVICE)
    
    # 加载最佳模型权重
    checkpoint = load_checkpoint(config.MODEL_SAVE_PATH)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    # 创建测试数据加载器
    test_loader = create_test_loader(config)
    
    # 预测
    predictions = []
    guids = []
    
    with torch.no_grad():
        pbar = tqdm(test_loader, desc='Predicting')
        for text, image, batch_guids in pbar:
            text, image = text.to(config.DEVICE), image.to(config.DEVICE)
            
            outputs = model(text, image)
            preds = torch.argmax(outputs, dim=1)
            
            predictions.extend(preds.cpu().numpy())
            guids.extend(batch_guids)
    
    # 映射回标签
    label_map = {0: 'positive', 1: 'neutral', 2: 'negative'}
    predicted_labels = [label_map[pred] for pred in predictions]
    
    # 创建结果DataFrame
    results_df = pd.DataFrame({
        'guid': guids,
        'tag': predicted_labels
    })
    
    # 保存结果
    results_df.to_csv(config.PREDICTIONS_PATH, index=False)
    print(f"Predictions saved to {config.PREDICTIONS_PATH}")
    
    # 打印前几个预测结果
    print("\nSample predictions:")
    print(results_df.head(10))
    
    return results_df

if __name__ == "__main__":
    config = Config()
    
    # 设置随机种子
    torch.manual_seed(config.SEED)
    
    # 进行预测
    results = predict(config)