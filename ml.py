import numpy as np
import matplotlib.pyplot as plt

#includes the cost function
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

# multiple regression method , uses dot product of weights as a vector and values as a vector
def mult_reg(w,x,b):

    f_wb = np.dot(w,x) + b
    
    return f_wb


"""

# vectorization prac

a = np.array([1,2,3,4,6,7])
print(a.shape) # shape attribute gives the dimensions 
print(a[-2]) # negative indexed count from the end after accessing the last element
try:
    c = a[10]
except Exception as e:
    print("Error handling message:")
    print(e)

# slicing
print(a[1:5:2]) # a[start:stop:step] , default step size is 1
print(a[3: ]) # assumes last or first when left blank

# can negate all values using -a, can find sum and mean using np functions, can take power using a**2

print(a + a)
try:
    print(a + a[1:4]) # can't work with vectors of different sizes , basically all lin alg properties hold with varying indices
except Exception as e:
    print("More error handling")
    print(e)


# Matrices Yipeee!

# It's just a multiple dimension array T-T 

b = np.random.random_sample((3,3)) # a 3x3 matrix with random values 
b = np.zeros((1,6)) # a 1x5 matrix 
c = np.array([[5],[3],[4],[4]]) # can also just use random values at indices

try:
    d = np.reshape(b, (3,2)) # used to reshape to a valid other dimension matrix
    e = np.reshape(c,(-1,2)) # -1 argument tells the routien to compute the rows given array size andcolumn size 
    print(e)
except Exception as e:
    print(e)

print(e[1, :]) # accessing row and sub values of rows , similar to the slicing in 1D arrays


""" 