import pandas as pd  
import sklearn.neighbors as knn
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error
import math

mydata=pd.read_csv("lung_cancer_progression_dataset_100k.csv")
x=mydata[["Age","SmokingYears","CigarettesPerDay","AirPollutionExposure","TumorSize_mm"]]
y=mydata[["CancerSeverityScore"]]
x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.2)
model=knn.KNeighborsRegressor(n_neighbors=3)
model.fit(x_train,y_train)
print(model.predict([[68,41,7,15.07,103.9]]))
 
y_prediction_value=model.predict(x_test)
mse=mean_squared_error(y_test,y_prediction_value)
print("MSE",mse)
print("RMSE",math.sqrt(mse))