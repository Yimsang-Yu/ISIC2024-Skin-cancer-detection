"""Model architectures."""

import torch
import torch.nn as nn
import torch.nn.functional as F
import timm


class GeM(nn.Module):
    """
    Generalized Mean Pooling.

    """
    
    def __init__(self, p=3, eps=1e-6):
        super(GeM, self).__init__()
        self.p = nn.Parameter(torch.ones(1) * p)
        self.eps = eps

    def forward(self, x):
        return F.avg_pool2d(
            x.clamp(min=self.eps).pow(self.p),
            (x.size(-2), x.size(-1))
        ).pow(1. / self.p)
        
    def __repr__(self):
        return (
            f"{self.__class__.__name__}("
            f"p={self.p.data.tolist()[0]:.4f}, eps={self.eps})"
        )


class ISICModel(nn.Module):
    
    def __init__(self, model_name, num_classes=1, pretrained=True, 
                 checkpoint_path=None, dropout_rate=0.5):
        super(ISICModel, self).__init__()
        self.model = timm.create_model(
            model_name, 
            pretrained=pretrained, 
            checkpoint_path=checkpoint_path
        )
        
        in_features = self.model.classifier.in_features
        
        # Replace classifier and global pool with custom layers
        self.model.classifier = nn.Identity()
        self.model.global_pool = nn.Identity()
        
        self.pooling = GeM()
        self.dropout = nn.Dropout(p=dropout_rate)
        self.linear = nn.Linear(in_features, num_classes)
        self.sigmoid = nn.Sigmoid()

    def forward(self, images):
        features = self.model(images)
        pooled_features = self.pooling(features).flatten(1)
        pooled_features = self.dropout(pooled_features)
        output = self.sigmoid(self.linear(pooled_features))
        return output


def build_model(config):
    model = ISICModel(
        model_name=config['model_name'],
        checkpoint_path=config.get('checkpoint_path'),
        dropout_rate=config.get('dropout_rate', 0.5)
    )
    model.to(config['device'])
    return model
