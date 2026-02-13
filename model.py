import torch.nn as nn
import torch

class ManualLinearRegression(nn.Module):
    def __init__(self): # for defining our parameters
        super().__init__()
        self.a=nn.Parameter(torch.randn(1, requires_grad=True, dtype=torch.float))
        self.b=nn.Parameter(torch.randn(1, requires_grad=True, dtype=torch.float))

    def forward(self, x): # this is the real computation
        return self.a + self.b*x

class LayerLinearRegression(nn.Module):
    def __init__(self):
        super().__init__()
        # no more harcoded linear regression
        self.linear = nn.Linear(1,1) #a 1,1 linear layer is basically linear regression

    def forward (self,x):
        return self.linear(x)