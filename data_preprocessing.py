import os
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import torchvision.transforms as transforms
from sklearn.model_selection import train_test_split
import re

class MultiModalDataset(Dataset):
    def __init__(self, data_df, data_dir, mode='train', max_len=128):
        self.data_df = data_df
        self.data_dir = data_dir
        self.mode = mode
        self.max_len = max_len
        
        # 图像预处理
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                              std=[0.229, 0.224, 0.225])
        ])
        
        # 标签映射
        self.label_map = {'positive': 0, 'neutral': 1, 'negative': 2}
        
    def __len__(self):
        return len(self.data_df)
    
    def clean_text(self, text):
        """简单的文本清洗"""
        if pd.isna(text):
            return ""
        # 移除特殊字符，保留基本标点
        text = re.sub(r'[^\w\s.,!?]', '', str(text))
        text = re.sub(r'\s+', ' ', text).strip()
        return text.lower()
    
    def __getitem__(self, idx):
        guid = str(self.data_df.iloc[idx]['guid'])
        
        # 读取文本
        txt_path = os.path.join(self.data_dir, f"{guid}.txt")
        try:
            with open(txt_path, 'r', encoding='utf-8', errors='ignore') as f:
                text = f.read().strip()
        except:
            text = ""
        
        text = self.clean_text(text)
        
        # 简单的文本编码（字符级）
        text_encoded = torch.zeros(self.max_len, dtype=torch.long)
        for i, char in enumerate(text[:self.max_len]):
            text_encoded[i] = ord(char) % 1000  # 简单字符编码
        
        # 读取图像
        img_path = os.path.join(self.data_dir, f"{guid}.jpg")
        try:
            image = Image.open(img_path).convert('RGB')
            image = self.transform(image)
        except:
            # 如果图像不存在或损坏，使用全黑图像
            image = torch.zeros(3, 224, 224)
        
        if self.mode == 'train':
            label = self.label_map[self.data_df.iloc[idx]['tag']]
            return text_encoded, image, label
        else:
            return text_encoded, image, guid

def create_data_loaders(config):
    """创建数据加载器"""
    # 读取训练数据
    train_df = pd.read_csv(config.TRAIN_FILE)
    
    # 划分训练集和验证集
    train_data, val_data = train_test_split(
        train_df, test_size=0.2, random_state=config.SEED, stratify=train_df['tag']
    )
    
    # 创建数据集
    train_dataset = MultiModalDataset(train_data, config.DATA_DIR, mode='train')
    val_dataset = MultiModalDataset(val_data, config.DATA_DIR, mode='train')
    
    # 创建数据加载器
    train_loader = DataLoader(
        train_dataset, batch_size=config.BATCH_SIZE, shuffle=True, num_workers=2
    )
    val_loader = DataLoader(
        val_dataset, batch_size=config.BATCH_SIZE, shuffle=False, num_workers=2
    )
    
    return train_loader, val_loader

def create_test_loader(config):
    """创建测试数据加载器"""
    test_df = pd.read_csv(config.TEST_FILE)
    test_dataset = MultiModalDataset(test_df, config.DATA_DIR, mode='test')
    
    test_loader = DataLoader(
        test_dataset, batch_size=config.BATCH_SIZE, shuffle=False, num_workers=2
    )
    
    return test_loader