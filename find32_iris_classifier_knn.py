import pandas as pd
import sklearn.neighbors as knn
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score,confusion_matrix
mydata=pd.read_csv("iris.csv")
print(mydata)
x=mydata[["SepalLengthCm","SepalWidthCm","PetalLengthCm","PetalWidthCm"]]
y=mydata[["Species"]]
x_train,x_test,y_train,y_test=train_test_split(x,y, test_size= 0.2)
model=knn.KNeighborsClassifier(n_neighbors=3)
model.fit(x_train,y_train)
y_prediction_value=model.predict(x_test)
print(model.predict([[5.0,3.6,1.4,0.2]]))
y_pred = model.predict(x_test)
print("ACCURACY SCORE:", round(accuracy_score(y_test,y_pred) * 100,2), "%")
print("CONFUSION MATRIX:")
print(confusion_matrix(y_test,y_pred))