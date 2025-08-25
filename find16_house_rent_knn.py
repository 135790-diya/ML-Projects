import pandas as pd 
from matplotlib import pyplot as plt 
import sklearn.neighbors as knn
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error
import math

mydata=pd.read_csv("house_rent_dataset_90k.csv")
x=mydata[["Distance_km"]]
y=mydata[["House_Rent"]]
x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.2)
model=knn.KNeighborsRegressor(n_neighbors=9)
model.fit(x_train,y_train)
print(model.predict([[13.5]]))
 
y_prediction_value=model.predict(x_test)
mse=mean_squared_error(y_test,y_prediction_value)
print("MSE",mse)
print("RMSE",math.sqrt(mse))