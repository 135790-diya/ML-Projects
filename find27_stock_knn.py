import pandas as pd  
import sklearn.neighbors as knn
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error
import math

mydata=pd.read_csv("scenario_4_stock_100k.csv")
x=mydata[["Open","Close","Volume","Moving_Avg"]]
y=mydata[["Price_Up_Tomorrow"]]
x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.2)
model=knn.KNeighborsRegressor(n_neighbors=3)
model.fit(x_train,y_train)
print(model.predict([[198.88,194.43,204117,200.19]]))
 
y_prediction_value=model.predict(x_test)
mse=mean_squared_error(y_test,y_prediction_value)
print("MSE",mse)
print("RMSE",math.sqrt(mse))