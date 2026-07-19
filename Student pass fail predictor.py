# so this will be my first ever ml model . lettssss gooooo...
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

#step1-dataset
data = {
    'HoursStudied' : [2,4,6,2,6,2,6,9,4,3],
    'Attendance' : [89,54,78,20,90,95,45,88,60,72],
    'Passed' : [1,0,1,0,1,1,0,1,0,0]
}

df = pd.DataFrame(data)
print(df)

x = df[['HoursStudied','Attendance']]
y = df['Passed']

#splitting the data
x_train,x_test,y_train,y_test = train_test_split(x,y,test_size = 0.2, random_state = 41)



# model
model = LogisticRegression()
model.fit(x_train,y_train)
print("Model training complete\n")


# evalute the model

y_pred = model.predict(x_test)
accuracy = accuracy_score(y_test,y_pred)
print(f"Model accuracy Score: {accuracy * 100:.2f}%")


# input
sample_student = pd.DataFrame([[3,68]], columns=['HoursStudied', 'Attendance'])
prediction = model.predict(sample_student)

if prediction == 0:
    print("Student will FAIL")
else:    
    print("The student will PASS")