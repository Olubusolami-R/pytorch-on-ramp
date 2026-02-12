import numpy as np

np.random.seed(42) #give me the same random numbers
x=np.random.randn(100,1) #give me a 2d x with each row having 1 feature
y= 1 + 2*x + .5*np.random.randn(100,1) # y = 1 + 2x + small random noise - simulating real world data

np.savez("dataset.npz", x=x, y=y)