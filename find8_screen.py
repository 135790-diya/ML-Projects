import pandas as pd 
from matplotlib import pyplot as plt 
import sklearn.linear_model as lm
mydata=pd.read_csv("screen.csv")
x=mydata[["screen_time"]]
y=mydata[["eye_strain_score"]]
model=lm.LinearRegression()
model.fit(x,y)
print(model.predict([[4.5]]))
print(model.coef_)
print(model.intercept_)
plt.scatter(x,y,color="green")
plt.xlabel("Screen time")
plt.ylabel("Eye Strain score")
plt.plot(x,model.predict(x),color="red")
plt.show()