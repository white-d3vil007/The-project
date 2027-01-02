import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.datasets import fetch_openml

X, y = fetch_openml("mnist_784", version=1, return_X_y=True, as_frame=False) # fetches the 70000 labelled digits
X = X / 255.0 # trandsorms to a range 0 - 1 easier to calulate ,( activation probability)
y = y.astype(int) # the output given as a final hint 
X_train, y_train = X[:60000], y[:60000] 
X_test, y_test = X[60000:], y[60000:]
Y_train = np.eye(10)[y_train] # makes a itentity , matrix of the size 10x10 , flexibitlity in rectangular dimensions
# also considered hot-encoding , where label 3 : [ 0 0 0 1 0 0 0 0 0], only that position is 1, picks one row per label the [y_train] part


# plt.imshow(X[4].reshape(28, 28))
# plt.show()

# radnom weights and biases
rng = np.random.default_rng(0)
W1 = rng.standard_normal((784, 128)) * np.sqrt(2 / 784) 
b1 = np.zeros(128)
W2 = rng.standard_normal((128, 10)) * np.sqrt(2 / 128)
b2 = np.zeros(10)

def relu(Z):
    return np.maximum(0, Z) 
   
def softmax(Z): 
    f = Z - np.max(Z, axis = 1, keepdims = True)
    f2 = np.exp(f)
    f3 = f2 / np.sum(f2, axis = 1, keepdims= True)

    return f3

def forward(X):  
    Z1 =  X @ W1 + b1
    A1 = relu(Z1)
    Z2 = A1 @ W2 + b2
    P = softmax(Z2)
    return Z1, A1, P

def loss(P, Y):   
    return np.mean(-1 * np.sum(Y * np.log(P + 1e-12), axis = 1))

def backward(X, Y, Z1, A1, P):
    m = X.shape[0]
    dZ2 = (P - Y) / m # mean error 
    dW2 = A1.T @ dZ2 # calculating weights using input derivatives , check formula 
    db2 = np.sum(dZ2, axis = 0)  # bias is a weight whose input is always one so u add up the errors
    dA1 = dZ2 @ W2.T # vice versa for inpits 
    dZ1 = dA1 * (Z1 > 0)  
    dW1 = X.T @ dZ1 # weights using inputs 
    db1 = np.sum(dZ1, axis = 0)  # adding errors, when a single variable affects multiple outputs , you add the partial derivative accross the rows 

    return dW1, db1, dW2, db2

W1_start, W2_start = W1.copy(), W2.copy()
losses, accs = [], []
alpha, batch, epochs = 0.1, 64, 10

for epoch in range(epochs):
    order = rng.permutation(len(X_train))
    epoch_losses = []

    for start in range(0,len(X_train),batch):
        idx = order[start: start + batch]
        Xb, Yb = X_train[idx] , Y_train[idx]

        Z1, A1, P = forward(Xb)
        dw1, db1, dw2, db2 = backward(Xb, Yb, Z1, A1, P)

        W1 -= alpha * dw1
        b1 -= alpha * db1
        W2 -= alpha * dw2
        b2 -= alpha * db2

        epoch_losses.append(loss(P, Yb))

    pred = forward(X_test)[2].argmax(axis = 1)
    losses.append(np.mean(epoch_losses))
    accs.append(np.mean(pred == y_test))
    change = np.abs(W1 - W1_start).mean()
    print(f"epoch {epoch+1}: loss {losses[-1]:.3f}, acc {accs[-1]:.3f}, W1 change {change:.4f}")

# 1. learning curves
fig, ax = plt.subplots(1, 2, figsize=(10, 4))
ax[0].plot(losses); ax[0].set_title("Loss")
ax[1].plot(accs); ax[1].set_title("Test accuracy")

# 2. what 16 hidden neurons look for
fig, axes = plt.subplots(4, 4, figsize=(7, 7))
for i, a in enumerate(axes.flat):
    a.imshow(W1[:, i].reshape(28, 28), cmap="RdBu")
    a.axis("off")

# 3. predictions on test images
fig, axes = plt.subplots(2, 5, figsize=(10, 4))
for i, a in enumerate(axes.flat):
    a.imshow(X_test[i].reshape(28, 28), cmap="gray")
    a.set_title(f"pred {pred[i]}, true {y_test[i]}")
    a.axis("off")

plt.show()




