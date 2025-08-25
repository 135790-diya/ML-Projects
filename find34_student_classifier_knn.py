from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
import sklearn.neighbors as knn
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import pandas as pd

 
data=pd.read_csv("student_Performance_Data_RealWorld.csv")
x = data[["Age","StudyHours","SleepHours","AttendancePercent","PracticeProblemsPerMonth","PreviousScore","ScreenTimeHours","ExerciseDaysPerWeek"]]
y = data[["PerformanceLabel"]]
x_train,x_test,y_train,y_test = train_test_split(x,y, test_size=0.2)
model = knn.KNeighborsClassifier(n_neighbors=4)
model.fit(x_train,y_train)
y_pred = model.predict(x_test)
a=int(input("Enter the Age:"))
b=float(input("Enter the StudyHours:"))
c=float(input("Enter the SleepHours:"))
d=float(input("Enter the AttendancePercent:"))
e=int(input("Enter the PracticeProblemsPerMonth:"))
f=float(input("Enter the PreviousScore:"))
g=float(input("Enter the ScreenTimeHours:"))
h=int(input("Enter the ExerciseDaysPerWeek:"))
print(model.predict([[a,b,c,d,e,f,g,h]]))
print("Accuracy Score:", round(accuracy_score(y_test,y_pred) * 100, 2), "%")
print("Confusion Matrix:")
print(confusion_matrix(y_test,y_pred))