import pandas as pd  
import sklearn.neighbors as knn
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error
import math

mydata=pd.read_csv("weather_data_80k.csv")
x=mydata[["Humidity(%)","WindSpeed","Rainfall(mm)","AirPressure"]]
y=mydata[["Temperature"]]
x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.2)
model=knn.KNeighborsRegressor(n_neighbors=30)
model.fit(x_train,y_train)
print(model.predict([[80,12.8,0.045,1456.89]]))
 
y_prediction_value=model.predict(x_test)
mse=mean_squared_error(y_test,y_prediction_value)
print("MSE",mse)
print("RMSE",math.sqrt(mse))