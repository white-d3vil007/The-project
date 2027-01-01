import numpy as np
import matplotlib.pyplot as plt
import copy, math


#includes the cost function and this is for the multiple LR ig
def compute_cost(x, y, w, b):

    m = x.shape[0]
    f_wb = np.zeros(m) # creates a 1D array with m no. of elements
    cost = 0
    for i in range(m):
        f_wb[i] = np.dot(x[i], w) + b
        cost = cost + (f_wb - y[i])**2

    cost = (1/(2*m)) * cost

    return cost

# computing the gradient
def compute_gradient(x,y,w,b) :
    m = x.shape[0]
    dj_dw = 0
    dj_db = 0
    f_wb = np.zeros(m)

    for i in range(m):
        f_wb = w*x[i] + b
        dj_dw_i = (f_wb - y[i]) * x[i] 
        dj_db_i = f_wb - y[i] 
        dj_db += dj_db_i
        dj_dw += dj_dw_i 
    dj_dw = dj_dw / m 
    dj_db = dj_db / m 
        
    return dj_dw, dj_db

# the gradient descent function 
def gradient_descent(x,y,w_in, b_in, alpha, num_iters, cost_function, gradient_function):

    b = b_in
    w = w_in 

    for i in range(num_iters):
        dj_dw, dj_db = gradient_function(x,y,w,b)

        b = b - alpha * dj_db
        w = w- alpha * dj_dw

    return w,b

# multiple regression method , uses dot product of weights as a vector and values as a vector
def mult_reg(w,x,b):

    f_wb = np.dot(w,x) + b
    
    return f_wb

# gradient for mult LR 
def compute_MLRgradient(x,y,w,b):
    m,n = x.shape
    dj_dw = np.zeros((n,))  
    dj_db = 0

    for i in range(m):
        err = (np.dot(x[i],w) + b) - y[i]

        for j in range(n):
            dj_dw[j] = dj_dw[j] + err * x[i,j]
        dj_db = dj_db + err

    dj_dw = dj_dw / m
    dj_db = dj_db / m

    return dj_dw,dj_db

# gradient descent for MLR 
def MLRgradient_descent(x,y,w,b,cost_function, gradient_function, alpha, num_iters):

    w_in = copy.deepcopy(w)
    b_in = b

    for i in range(num_iters):

        dj_dw, dj_db = gradient_function(x,y,w,b)
        w = w - alpha * dj_dw
        b = b - alpha * dj_db

    return w,b


# z-score normalization for feature scaling , better for optimizing gradient descent , not getting oval contour plots
def zscore_norm(x):

    # basically z = (x - mu) / sigma , nomalization

    mu = np.mean(x, axis = 0) # 0 is mean of colums, 1 is for rows , good practice when we come across higher dimensional vectors
    sd = np.std(x, axis = 0)

    x_norm = (x - mu) / sd

    return x_norm

# sigmoid fucntion , for classification
def sigmoid(z):

    g = 1/(1 + np.exp(-z))
    return g


# didn't do anything today T-T on december 30th 

def compute_logCost(X,y,w,b):

    m = X.shape[0]
    cost = 0
    for i in range(m):
        f = sigmoid(np.dot(w.x[i]) + b)
        cost += -y[i]*np.log(f) - (1-y[i]) * np.log(1-f)

    cost = cost / m 
    return cost


