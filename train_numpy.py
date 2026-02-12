import numpy as np

data=np.load("dataset.npz")
x=data["x"]
y=data["y"]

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
    # Step 1: predict and measure error
    y_hat=a + b*x_train #my model's prediction
    error=y_train-y_hat
    loss=np.mean(error**2)
    print(f"Epoch {epoch}, and the loss (mean square error): {loss}")

    # Step 2: Use the hand derived derivative (dloss/da and dloss/db) to compute the gradients of parameters a and b
    # basically manual backprop
    a_grad=-2 * np.mean(error)
    b_grad=-2 * np.mean(x_train * error)

    #Step 3: Do gradient descent with the gradients
    a = a - lr * a_grad
    b = b - lr * b_grad

print(a,b)

#should be equal
from sklearn.linear_model import LinearRegression
linr = LinearRegression()
linr.fit(x_train, y_train)
print(linr.intercept_, linr.coef_[0])