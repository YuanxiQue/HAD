import torch 
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import math
#================================================================================================
Batchsize = 3
DIM_IN1 = 3
DIM_IN2 = 29
DIM_OUT = 2
#================================================================================================

class TabMLP(nn.Module):
    def __init__(self, dim_in,  dim_hidden):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(dim_in, dim_hidden // 4),
            nn.LayerNorm(dim_hidden // 4),
            nn.GELU(),
            
            # nn.Dropout(0.1),
            
            nn.Linear(dim_hidden // 4, dim_hidden // 2),
            nn.LayerNorm(dim_hidden // 2),
            nn.GELU(),
            
            nn.Dropout(0.1),

            nn.Linear(dim_hidden // 2, dim_hidden),
            nn.LayerNorm(dim_hidden),
            nn.GELU(),
        )

    def forward(self, x):
        return self.mlp(x)
    
#================================================================================================
class ScaNet(nn.Module):
    def __init__(self, dim_in=29, dim_out=2, dim_hidden=1024, is_Feature=False):
        super().__init__()
        self.is_Feature = is_Feature
        self.mlp_sca = TabMLP(dim_in, dim_hidden)
        self.classifier = nn.Linear(dim_hidden, dim_out)

    def forward(self, x):
        x = x.float()
        x = self.mlp_sca(x)
        if self.is_Feature == False:
            x = self.classifier(x)
        return x
#================================================================================================
class BioNet(nn.Module):
    def __init__(self, dim_in=3, dim_out=2, dim_hidden=1024, is_Feature=False):
        super().__init__()
        self.is_Feature = is_Feature
        self.mlp_bio = TabMLP(dim_in, dim_hidden)
        self.classifier = nn.Linear(dim_hidden, dim_out)

    def forward(self, x):
        x = x.float()
        x = self.mlp_bio(x)
        if self.is_Feature == False:
            x = self.classifier(x)
        return x
#================================================================================================

if __name__ == "__main__":

    """Test"""
    model1 = BioNet
    model2 = ScaNet

    print(model1(is_Feature = True)(torch.randn(Batchsize, DIM_IN1)).shape)
    print(model2(is_Feature = True)(torch.randn(Batchsize, DIM_IN2)).shape)