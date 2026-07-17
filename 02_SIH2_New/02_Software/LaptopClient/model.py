import torch
import torch.nn as nn

class SpectroNet(nn.Module):
    def __init__(self, input_size=18, num_classes=6):
        super(SpectroNet, self).__init__()
        # Deep network architecture to leverage the RTX 3050 GPU
        self.network = nn.Sequential(
            nn.Linear(input_size, 256),
            nn.ReLU(),
            nn.BatchNorm1d(256),
            nn.Dropout(0.3),
            
            nn.Linear(256, 512),
            nn.ReLU(),
            nn.BatchNorm1d(512),
            nn.Dropout(0.3),
            
            nn.Linear(512, 512),
            nn.ReLU(),
            nn.BatchNorm1d(512),
            nn.Dropout(0.3),
            
            nn.Linear(512, 128),
            nn.ReLU(),
            nn.BatchNorm1d(128),
            
            nn.Linear(128, num_classes)
        )
        
    def forward(self, x):
        return self.network(x)
