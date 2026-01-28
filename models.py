import torch
import torch.nn as nn
import torchvision.models as models
from config import Config

class TextCNN(nn.Module):
    """简单的文本CNN模型"""
    def __init__(self, vocab_size=1000, embed_dim=256, hidden_dim=128, num_classes=3):
        super(TextCNN, self).__init__()
        
        self.embedding = nn.Embedding(vocab_size, embed_dim)
        
        # 多个卷积核大小
        self.convs = nn.ModuleList([
            nn.Conv1d(embed_dim, hidden_dim, kernel_size=k, padding=k//2)
            for k in [3, 4, 5]
        ])
        
        self.dropout = nn.Dropout(0.3)
        self.fc = nn.Linear(hidden_dim * 3, hidden_dim)
        
    def forward(self, x):
        # x: [batch_size, seq_len]
        embedded = self.embedding(x)  # [batch_size, seq_len, embed_dim]
        embedded = embedded.permute(0, 2, 1)  # [batch_size, embed_dim, seq_len]
        
        conv_results = []
        for conv in self.convs:
            conv_out = torch.relu(conv(embedded))
            pooled = torch.max(conv_out, dim=2)[0]
            conv_results.append(pooled)
        
        concatenated = torch.cat(conv_results, dim=1)
        features = self.dropout(concatenated)
        features = self.fc(features)
        
        return features

class MultiModalModel(nn.Module):
    """多模态融合模型"""
    def __init__(self, config):
        super(MultiModalModel, self).__init__()
        
        # 文本分支
        self.text_model = TextCNN(
            vocab_size=1000,
            embed_dim=config.TEXT_EMBED_DIM,
            hidden_dim=config.HIDDEN_DIM
        )
        
        # 图像分支 - 使用预训练的ResNet18
        resnet = models.resnet18(pretrained=True)
        # 移除最后的全连接层
        self.img_backbone = nn.Sequential(*list(resnet.children())[:-1])
        self.img_fc = nn.Linear(512, config.HIDDEN_DIM)
        
        # 融合分类器
        self.fusion = nn.Sequential(
            nn.Linear(config.HIDDEN_DIM * 2, config.HIDDEN_DIM),
            nn.ReLU(),
            nn.Dropout(config.DROPOUT),
            nn.Linear(config.HIDDEN_DIM, config.NUM_CLASSES)
        )
        
    def forward(self, text, image):
        # 文本特征
        text_features = self.text_model(text)  # [batch_size, hidden_dim]
        
        # 图像特征
        img_features = self.img_backbone(image)
        img_features = img_features.view(img_features.size(0), -1)
        img_features = self.img_fc(img_features)  # [batch_size, hidden_dim]
        
        # 特征融合（拼接）
        combined = torch.cat([text_features, img_features], dim=1)
        
        # 分类
        logits = self.fusion(combined)
        
        return logits

class TextOnlyModel(nn.Module):
    """仅文本模型（用于消融实验）"""
    def __init__(self, config):
        super(TextOnlyModel, self).__init__()
        
        self.text_model = TextCNN(
            vocab_size=1000,
            embed_dim=config.TEXT_EMBED_DIM,
            hidden_dim=config.HIDDEN_DIM
        )
        
        self.classifier = nn.Sequential(
            nn.Linear(config.HIDDEN_DIM, config.HIDDEN_DIM),
            nn.ReLU(),
            nn.Dropout(config.DROPOUT),
            nn.Linear(config.HIDDEN_DIM, config.NUM_CLASSES)
        )
        
    def forward(self, text, image=None):
        text_features = self.text_model(text)
        logits = self.classifier(text_features)
        return logits

class ImageOnlyModel(nn.Module):
    """仅图像模型（用于消融实验）"""
    def __init__(self, config):
        super(ImageOnlyModel, self).__init__()
        
        resnet = models.resnet18(pretrained=True)
        self.img_backbone = nn.Sequential(*list(resnet.children())[:-1])
        
        self.classifier = nn.Sequential(
            nn.Linear(512, config.HIDDEN_DIM),
            nn.ReLU(),
            nn.Dropout(config.DROPOUT),
            nn.Linear(config.HIDDEN_DIM, config.NUM_CLASSES)
        )
        
    def forward(self, text=None, image=None):
        img_features = self.img_backbone(image)
        img_features = img_features.view(img_features.size(0), -1)
        logits = self.classifier(img_features)
        return logits