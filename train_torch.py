import torch
import torch.optim as optim
import torch.nn as nn
import numpy as np

from dataset import MyDataset
from model import LayerLinearRegression
from torch.utils.data import DataLoader
from torch.utils.data.dataset import random_split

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

torch.manual_seed(42)
# converting the numpy ndarray to pytorch tensors
x_train_tensor=torch.from_numpy(x_train).float()
y_train_tensor=torch.from_numpy(y_train).float()

#------------------------End of Data Generation Process-----------------------#
num_epochs=1000
lr=1e-1
model = LayerLinearRegression().to(device) # import the newly created model # move it to the same device as data
optimizer=optim.SGD(model.parameters(), lr=lr) # replace the hardcoded model parameters
loss_fn = nn.MSELoss(reduction='mean')

# Now we're wrapping the tensors in a Dataset class, this is to enable the use of dataloader for batching and all
data=MyDataset(x_train_tensor, y_train_tensor)

train_size = int(0.8 * len(data))
val_size = len(data) - train_size
# Do pytorch's version of train_test_split: random_split
train_data,val_data=random_split(data,[train_size,val_size])

train_loader=DataLoader(dataset=train_data, batch_size=16, shuffle=True)
val_loader=DataLoader(dataset=val_data, batch_size=20, shuffle=True)

def make_train_step(model, optimizer, loss_fn):
    def train_step(x,y):
        model.train()  # Not the training, but sets the model in training mode

        y_hat = model(x_train_tensor)  # new method of training the model with our data

        loss = loss_fn(y_train_tensor, y_hat)  # we use automatic loss

        loss.backward()  # we've ditched the manual gradient computation, we just use one line!

        optimizer.step()  # this handles the manual update issue

        # For some reason pytorch accumulates gradients, but we don't want that.
        optimizer.zero_grad()

        return loss.item()
    return train_step

train_step=make_train_step(model, optimizer, loss_fn)
losses=[]
val_losses=[]

for epoch in range(num_epochs):
    for x_batch, y_batch in train_loader:
        x_batch=x_batch.to(device)
        y_batch=y_batch.to(device)
        loss=train_step(x_batch,y_batch)
        losses.append(loss)

    # Now we implement validation after each training per epoch
    with torch.no_grad():
        for x_val, y_val in val_loader:
            x_val=x_val.to(device)
            y_val=y_val.to(device)

            #no loss here cos it's validation
            model.eval()
            y_hat = model(x_val)
            val_loss = loss_fn(y_val, y_hat)
            val_losses.append(val_loss.item())

print(model.state_dict())