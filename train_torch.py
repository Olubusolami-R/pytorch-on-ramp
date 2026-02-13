import torch
import torch.optim as optim
import torch.nn as nn
from torchviz import make_dot
import numpy as np

print(torch.backends.mps.is_available())
device = 'cuda' if torch.cuda.is_available() else 'cpu'

data=np.load("dataset.npz")
x=data["x"]
y=data["y"]

idx = np.arange(100)
np.random.shuffle(idx) # not really necessary here; data is already random. But a best practice in some cases.

train_idx = idx[:80]
val_idx = idx[80:]

x_train, y_train = x[train_idx], y[train_idx]
x_val, y_val = x[val_idx], y[val_idx]

# converting the numpy ndarray to pytorch tensors
x_train_tensor=torch.from_numpy(x_train).float().to(device)
y_train_tensor=torch.from_numpy(y_train).float().to(device)

a=torch.randn(1, requires_grad=True, device=device, dtype=torch.float)
b=torch.randn(1, requires_grad=True, device=device, dtype=torch.float)

print(a,b)

num_epochs=1000
lr=1e-1

for epoch in range(num_epochs):
    y_hat= a + b*x_train_tensor
    error=y_train_tensor-y_hat
    loss=(error**2).mean()

    loss.backward() # we've ditched the manual gradient computation, we just use one line!

    with torch.no_grad(): #we're telling pytorch to not compute gradients at this step
        a-=lr*a.grad
        b-=lr*b.grad

    # For some reason pytorch accumulates gradients, but we don't want that.
    a.grad.zero_()
    b.grad.zero_()

print(a,b)