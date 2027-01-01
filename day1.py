import numpy as np
import matplotlib.pyplot as plt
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
def gradients(X,y,w,b):
    m = X.shape[0]

    err = predict(X,w,b) - y
    dw = (1 / m) * (X.T @ err)
    db = (1 / m) * np.sum(err)

    return dw, db

def grad_desc(X, y, w_in, b_in, alpha, num_iters):
    w = w_in.copy()
    b = b_in 
    history = []

    for i in range(num_iters):
        dw, db = gradients(X,y,w,b)

        w = w - alpha * dw
        b = b - alpha * db

        history.append(loss(X,y,w,b))
    return w,b, history

X = rng.standard_normal((200, 3))
true_w = np.array([2.0, -1.0, 0.5])
y = X @ true_w + 3 + 0.1 * rng.standard_normal(200) 

w,b, history= grad_desc(X,y,np.zeros(3),0,0.1,500)
print(w,b)

plt.plot(history)
# plt.show()

def grad(X,Y,w,b, h):

    dw = np.zeros_like(w)
    for i in range(len(w)):
        w_plus = w.copy()
        w_minus = w.copy()
        w_plus[i] += h
        w_minus[i] -= h
        dw[i] = (loss(X,Y,w_plus, b) - loss(X,Y,w_minus,b)) / (2 * h)

    db = ((loss(X,Y,w, b + h) - loss(X,Y,w,b - h))) / (2 * h)
    
    return dw,db

dw, db = grad(X,y,w,b, 1e-5) 
print(dw,db)

w_test = rng.standard_normal(3)
b_test = rng.standard_normal()

dw_num, db_num = grad(X, y, w_test, b_test, 1e-5)
dw_an, db_an = gradients(X, y, w_test, b_test)

print(dw_num, dw_an, db_num, db_an)
print(np.allclose(dw_num, dw_an), np.allclose(db_num, db_an))

y_class = (X @ true_w + 0.5 > 0).astype(float)

def sigmoid(z):
    g = 1 / ( 1 + np.exp(-z))
    return g



