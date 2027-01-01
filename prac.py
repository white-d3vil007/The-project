import ml
import numpy as np
import matplotlib.pyplot as plt

# VECTORIZATION PRAC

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
"""
# FEATURE ENGINERRING AND POLY REGRESSION PRAC

x = np.arange(0,20,1)
y = x**2
#plt.scatter(x,y, marker = 'x',  c ='r')
#plt.legend()
#plt.show()
x = np.c_[x, x**2, x**3] # c_ turns 1D arrays into 2D features matrix side by side as coloumns

# add mean_normalization , changed the method to only give the changed normalized score, they are identical to the real one
x = ml.zscore_norm(x)

# can also do more complicated ones like and more vals for x to find the best w and b
y = np.cos(x/2)

fig,ax=plt.subplots(1, 3, figsize=(12, 3), sharey=True)
for i in range(len(ax)):
    ax[i].scatter(x[:,i],y) # plotting each coloumn as a scatter plot
ax[0].set_ylabel("y")
plt.show()
print(x)

"""
# Now using the scikit learn library 

X_train = np.arange(1,200,1).reshape(-1,1)
Y_train = 3 * X_train.ravel() + 5 + np.random.randn(len(X_train)) * 20

# scaler object with fit_transform method to normalize the data
scaler = StandardScaler()
X_norm = scaler.fit_transform(X_train) 

# creating and fitting a regression model
sgdr = SGDRegressor(max_iter=1000)
sgdr.fit(X_norm, Y_train)

# to see the coeffecients and intercept , basically the w and b
b_norm = sgdr.intercept_
w_norm = sgdr.coef_
print(f"model parameters:      w: {w_norm}, b:{b_norm}")

# to make predictions 
y_pred_sgd = sgdr.predict(X_norm)

# make a prediction using w,b. 
y_pred = np.dot(X_norm, w_norm) + b_norm 
"""