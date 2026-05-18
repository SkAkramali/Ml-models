import numpy as np
from sklearn import linear_model

arr1 = np.array([1, 2, 3, 4, 5]).reshape(-1, 1)
 
arr2 = np.array([1, 4, 9, 16, 25])

reg = linear_model.LinearRegression()
 
reg.fit(arr1, arr2)

print("Coefficient:", reg.coef_)

print("Intercept:", reg.intercept_)

print("Prediction for 6:", reg.predict([[6]]))