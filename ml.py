import numpy as np
import matplotlib.pyplot as plt

#includes the cost function
def compute_cost(x, y, w, b):
    m = x.shape[0]
    f_wb = np.zeros(m) # creates a 1D array with m no. of elements
    cost_sum = 0
    for i in range(m):
        f_wb[i] = w*x[i] + b
        cost = (f_wb - y[i])**2
        cost_sum = cost_sum + cost
        total_cost = (1/(2*m))*cost_sum

    return total_cost

# computing the gradient
def compute_gradient(x,y,w,b) :
    m = x.shape[0]
    dj_dw = 0
    dj_db = 0
    f_wb = np.zeros(m)

    for i in range(m):
        f_wb[i] = w*x[i] + b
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