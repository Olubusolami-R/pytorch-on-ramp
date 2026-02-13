import torch.nn as nn
import torch

class ManualLinearRegression(nn.Module):
    def __init__(self): # for defining our parameters
        super().__init__()
        self.a=nn.Parameter(torch.randn(1, requires_grad=True, dtype=torch.float))
        self.b=nn.Parameter(torch.randn(1, requires_grad=True, dtype=torch.float))

    def forward(self, x): # this is the real computation
        return self.a * x + self.b

