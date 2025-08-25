import pandas as pd
import sklearn.neighbors as knn
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score,confusion_matrix
mydata=pd.read_csv("cancer.csv")
x=mydata[["radius_mean","texture_mean","perimeter_mean","area_mean","smoothness_mean","compactness_mean","concavity_mean","concave points_mean","symmetry_mean","fractal_dimension_mean","radius_se","texture_se","perimeter_se","area_se","smoothness_se","compactness_se","concavity_se","concave points_se","symmetry_se","fractal_dimension_se","radius_worst","texture_worst","perimeter_worst","area_worst","smoothness_worst","compactness_worst","concavity_worst","concave points_worst","symmetry_worst","fractal_dimension_worst"]]
y=mydata[["diagnosis"]]
x_train,x_test,y_train,y_test=train_test_split(x,y, test_size= 0.2)
model=knn.KNeighborsClassifier(n_neighbors=3)
model.fit(x_train,y_train)
y_prediction_value=model.predict(x_test)

res=model.predict([[13.54,14.36,87.46,566.3,0.09779,0.08129,0.06664,0.04781,0.1885,0.05766,0.2699,0.7886,2.058,23.56,0.008462,0.0146,0.02387,0.01315,0.0198,0.0023,15.11,19.26,99.7,711.2,0.144,0.1773,0.239,0.1288,0.2977,0.07259]])
print(res[0])

if res[0]=="M":
    print("Cancerouos")
else:
    print("Safe")    
y_pred = model.predict(x_test)
print("ACCURACY SCORE:", round(accuracy_score(y_test,y_pred) * 100,2), "%")
print("CONFUSION MATRIX:")
print(confusion_matrix(y_test,y_pred))