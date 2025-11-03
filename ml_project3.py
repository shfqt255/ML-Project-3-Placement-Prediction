import pandas as pd
import numpy as np

df=pd.read_csv("placement.csv")
df.head()

df=df.iloc[:, 1:4]

import matplotlib.pyplot as plt
plt.scatter(df["cgpa"], df["iq"], c=df["placement"])

x = df.iloc[:, 0:2]  # cgpa, iq
y = df.iloc[:, -1]  

from sklearn.model_selection import train_test_split
x_train,x_test,Y_train,Y_test=train_test_split(x,y, test_size=0.2)

# from sklearn.preprocessing import StandardScaler
# scaler=StandardScaler()
# x_train=scaler.fit_transform(x_train)
# x_test=scaler.transform(x_test)

from sklearn.linear_model import LogisticRegression
model=LogisticRegression()
model.fit(x_train, Y_train)

y_pred=model.predict(x_test)

cgpa=float(input("Enter cgpa: "))
iq=int(input("Enter Iq: "))
prediction = model.predict([[cgpa, iq]])

if prediction[0] == 1:
    print("You are Hired")
else:
    print("You failed to get hired")


from sklearn.metrics import accuracy_score
print(accuracy_score(Y_test, y_pred))

