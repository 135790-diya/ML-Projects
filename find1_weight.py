import pandas as pd 
from matplotlib import pyplot as plt
import sklearn.linear_model as lm
mydata=pd.read_csv("height_weight_data.csv")
x=mydata[["height"]]
y=mydata[["weight"]]
model=lm.LinearRegression()
model.fit(x,y)
print(model.predict([[160]]))
print(model.coef_)
print(model.intercept_)
plt.scatter(x,y,color="green")
plt.xlabel("Height")
plt.ylabel("Weight")
plt.plot(x,model.predict(x),color="red")
plt.show()