import numpy as np

np=np.load("dataset.npz")
x=np["x"]
y=np["y"]

idx = np.arange(100)
np.random.shuffle(idx) # not really necessary here; data is already random. But a best practice in some cases.

train_idx = idx[:80]
val_idx = idx[80:]

x_train, y_train = x[train_idx], y[train_idx]
x_val, y_val = x[val_idx], y[val_idx]

#simulating the random values that start the weights in a network
a=np.random.randn(1)
b=np.random.randn(1)

print(a,b)

lr=1e-1

num_epochs=1000

for epoch in range(num_epochs):
    y_hat=a+b*x_train