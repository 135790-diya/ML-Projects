import pandas as pd  
import sklearn.neighbors as knn
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error
import math

mydata=pd.read_csv("student_performance_80k.csv")
x=mydata[["StudyHours","SleepHours","Attendance(%)","Age"]]
y=mydata[["ExamScore"]]
x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.2)
model=knn.KNeighborsRegressor(n_neighbors=9)
model.fit(x_train,y_train)
print(model.predict([[6,8,68,18]]))
 
y_prediction_value=model.predict(x_test)
mse=mean_squared_error(y_test,y_prediction_value)
print("MSE",mse)
print("RMSE",math.sqrt(mse))