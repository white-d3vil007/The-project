import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import fetch_openml

rng = np.random.default_rng(0)

A = rng.standard_normal((4, 3))
B = rng.standard_normal((3, 2))
v = np.array([1.0, 2.0, 3.0])  

print((A @ B).shape) # matrix multiplication 
print((A @ v).shape)
print((A.T).shape)  # transposing it 
print((A * v).shape) # element wise multiplication 
print((A.mean(axis = 0)).shape) # mean of the coloumns

rows_A, col_A = A.shape
rows_B, col_B = B.shape

# implementing matrix multiplication
C_loop = np.zeros((rows_A, col_B))
for i in range(rows_A):                     # for all rows
    for j in range(col_B):                  # for all coloumns 
        for k in range(col_A):              # doing a dot product of the rows and coloums 
            C_loop[i,j] += A[i,k] * B[k, j] 

print(np.allclose(A @ B, C_loop))


def predict(X,w,b) : 
    return X @ w + b

def loss(X,Y,w,b):

    m = X.shape[0]
    err = predict(X,w,b) - Y
    return (1/(2 * m)) * np.sum(err**2) 


# gradients of the cost function
def linear_grad(X,y,w,b):
    m = X.shape[0]

    err = predict(X,w,b) - y
    dw = (1 / m) * (X.T @ err)
    db = (1 / m) * np.sum(err)

    return dw, db

def grad_desc(X, y, w_in, b_in,alpha, num_iters, grad_fn, cost_fn):
    w = w_in.copy()
    b = b_in 
    history = []

    for i in range(num_iters):
        dw, db = grad_fn(X,y,w,b)

        w = w - alpha * dw
        b = b - alpha * db 

        history.append(cost_fn(X,y,w,b))
    return w,b, history 

X = rng.standard_normal((200, 3))
true_w = np.array([2.0, -1.0, 0.5])
y = X @ true_w + 3 + 0.1 * rng.standard_normal(200) 

w,b, history= grad_desc(X,y,np.zeros(3),0,0.1,500 ,linear_grad, loss)
print(w,b)

plt.plot(history)
# plt.show()

def grad(X,Y,w,b,h,loss):

    dw = np.zeros_like(w)
    for i in range(len(w)):
        w_plus = w.copy()
        w_minus = w.copy()
        w_plus[i] += h
        w_minus[i] -= h
        dw[i] = (loss(X,Y,w_plus, b) - loss(X,Y,w_minus,b)) / (2 * h)

    db = ((loss(X,Y,w, b + h) - loss(X,Y,w,b - h))) / (2 * h)
    
    return dw,db

w_test = rng.standard_normal(3)
b_test = rng.standard_normal()

dw_num, db_num = grad(X, y, w_test, b_test, 1e-5, loss)
dw_an, db_an = linear_grad(X, y, w_test, b_test)

print(dw_num, dw_an, db_num, db_an)
print(np.allclose(dw_num, dw_an), np.allclose(db_num, db_an))

# LOG REGRESSION

def sigmoid(z):
    g = 1 / ( 1 + np.exp(-z))
    return g

def predict_proba(X,w,b):
    return sigmoid(predict(X,w,b))

def log_loss(X,y,w,b):

    m = X.shape[0]
    y_hat = predict_proba(X,w,b)

    # Clip probabilities slightly away from 0 and 1 to avoid log(0) -> NaN
    eps = 1e-15
    p = np.clip(y_hat, eps, 1 - eps) # clip( a, a_min, a_max) , any value here values smaller than eps are set to eps , same for a_max
    return -(1 / m) * np.sum(y * np.log(p) + (1 - y) * np.log(1 - p)) 

def log_grad(X,y,w,b):
    m = X.shape[0]
    err = predict_proba(X,w,b) - y 
    
    dw = (1 / m) * (X.T @ err) 
    db = (1 / m) * np.sum(err)

    return dw, db


y_class = (X @ true_w + 0.5 > 0).astype(float)
w,b, history = grad_desc(X,y_class,np.zeros(X.shape[1]),0,0.5,500,log_grad,log_loss)

# gradient check for logistic regression
dw_num, db_num = grad(X, y_class, w_test, b_test, 1e-5, log_loss)
dw_an, db_an = log_grad(X, y_class, w_test, b_test)
print(np.allclose(dw_num, dw_an), np.allclose(db_num, db_an))

# accuracy
p = predict_proba(X, w, b)
print("accuracy:", np.mean((p > 0.5) == y_class))

plt.figure()   # keeps this curve off the linear regression plot
plt.plot(history)
#plt.show()
