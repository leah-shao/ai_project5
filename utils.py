import torch
import os
import numpy as np
from sklearn.metrics import classification_report

def save_checkpoint(state, filename="checkpoints/best_model.pth"):
    """保存模型检查点"""
    torch.save(state, filename)
    print(f"Model saved to {filename}")

def load_checkpoint(filename):
    """加载模型检查点"""
    if os.path.exists(filename):
        checkpoint = torch.load(filename, map_location='cpu')
        print(f"Model loaded from {filename}")
        return checkpoint
    else:
        raise FileNotFoundError(f"Checkpoint {filename} not found")

def calculate_metrics(true_labels, pred_labels):
    """计算评估指标"""
    from sklearn.metrics import accuracy_score, precision_recall_fscore_support
    
    accuracy = accuracy_score(true_labels, pred_labels)
    precision, recall, f1, _ = precision_recall_fscore_support(
        true_labels, pred_labels, average='weighted'
    )
    
    return {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1': f1
    }

def print_classification_report(true_labels, pred_labels, target_names=None):
    """打印分类报告"""
    if target_names is None:
        target_names = ['positive', 'neutral', 'negative']
    
    report = classification_report(
        true_labels, pred_labels, 
        target_names=target_names,
        digits=4
    )
    print(report)
    return report