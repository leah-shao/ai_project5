import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm
import numpy as np
from sklearn.metrics import accuracy_score, f1_score
import os

from config import Config
from data_preprocessing import create_data_loaders
from models import MultiModalModel, TextOnlyModel, ImageOnlyModel
from utils import save_checkpoint, load_checkpoint

def train_epoch(model, train_loader, criterion, optimizer, device, epoch):
    """训练一个epoch"""
    model.train()
    total_loss = 0
    all_preds = []
    all_labels = []
    
    pbar = tqdm(train_loader, desc=f'Epoch {epoch+1} [Train]')
    for batch_idx, (text, image, labels) in enumerate(pbar):
        text, image, labels = text.to(device), image.to(device), labels.to(device)
        
        optimizer.zero_grad()
        outputs = model(text, image)
        loss = criterion(outputs, labels)
        
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
        preds = torch.argmax(outputs, dim=1)
        
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())
        
        pbar.set_postfix({'loss': loss.item()})
    
    avg_loss = total_loss / len(train_loader)
    accuracy = accuracy_score(all_labels, all_preds)
    f1 = f1_score(all_labels, all_preds, average='weighted')
    
    return avg_loss, accuracy, f1

def validate(model, val_loader, criterion, device):
    """验证"""
    model.eval()
    total_loss = 0
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        pbar = tqdm(val_loader, desc='[Val]')
        for text, image, labels in pbar:
            text, image, labels = text.to(device), image.to(device), labels.to(device)
            
            outputs = model(text, image)
            loss = criterion(outputs, labels)
            
            total_loss += loss.item()
            preds = torch.argmax(outputs, dim=1)
            
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    
    avg_loss = total_loss / len(val_loader)
    accuracy = accuracy_score(all_labels, all_preds)
    f1 = f1_score(all_labels, all_preds, average='weighted')
    
    return avg_loss, accuracy, f1

def train(config, model_type='multimodal'):
    """主训练函数"""
    # 创建数据加载器
    train_loader, val_loader = create_data_loaders(config)
    
    # 选择模型
    if model_type == 'multimodal':
        model = MultiModalModel(config)
    elif model_type == 'text':
        model = TextOnlyModel(config)
    elif model_type == 'image':
        model = ImageOnlyModel(config)
    else:
        raise ValueError(f"Unknown model type: {model_type}")
    
    model = model.to(config.DEVICE)
    
    # 损失函数和优化器
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=config.LEARNING_RATE)
    
    # 训练循环
    best_val_f1 = 0
    train_losses, val_losses = [], []
    train_accs, val_accs = [], []
    
    for epoch in range(config.EPOCHS):
        # 训练
        train_loss, train_acc, train_f1 = train_epoch(
            model, train_loader, criterion, optimizer, config.DEVICE, epoch
        )
        
        # 验证
        val_loss, val_acc, val_f1 = validate(
            model, val_loader, criterion, config.DEVICE
        )
        
        # 记录
        train_losses.append(train_loss)
        val_losses.append(val_loss)
        train_accs.append(train_acc)
        val_accs.append(val_acc)
        
        print(f'\nEpoch {epoch+1}:')
        print(f'Train - Loss: {train_loss:.4f}, Acc: {train_acc:.4f}, F1: {train_f1:.4f}')
        print(f'Val   - Loss: {val_loss:.4f}, Acc: {val_acc:.4f}, F1: {val_f1:.4f}')
        
        # 保存最佳模型
        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            save_checkpoint({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_f1': val_f1,
                'config': config
            }, filename=f"checkpoints/best_{model_type}_model.pth")
            print(f"Saved best model with val_f1: {val_f1:.4f}")
    
    print(f"\nBest validation F1: {best_val_f1:.4f}")
    
    return model, best_val_f1

def ablation_study(config):
    """消融实验"""
    print("="*50)
    print("Running ablation study...")
    print("="*50)
    
    results = {}
    
    # 训练多模态模型
    print("\n1. Training multimodal model...")
    multimodal_model, multimodal_f1 = train(config, model_type='multimodal')
    results['multimodal'] = multimodal_f1
    
    # 训练仅文本模型
    print("\n2. Training text-only model...")
    text_model, text_f1 = train(config, model_type='text')
    results['text_only'] = text_f1
    
    # 训练仅图像模型
    print("\n3. Training image-only model...")
    image_model, image_f1 = train(config, model_type='image')
    results['image_only'] = image_f1
    
    # 打印结果
    print("\n" + "="*50)
    print("Ablation Study Results:")
    print("="*50)
    for model_type, f1 in results.items():
        print(f"{model_type}: F1 = {f1:.4f}")
    
    return results

if __name__ == "__main__":
    config = Config()
    
    # 创建检查点目录
    os.makedirs("checkpoints", exist_ok=True)
    
    # 设置随机种子
    torch.manual_seed(config.SEED)
    np.random.seed(config.SEED)
    
    # 运行消融实验
    results = ablation_study(config)
    
    print("\nTraining completed!")