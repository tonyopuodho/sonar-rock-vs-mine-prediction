import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

sonar_data = pd.read_csv('/home/tony-ochieng/Desktop/Artificial intelligence/sonar_rock_vs_mine_prediction/sonar data.csv', header= None)

X = sonar_data.drop(columns= 60, axis= 1)
Y = sonar_data[60]

# spliting into test data and label data

X_train, X_test,Y_train,Y_test = train_test_split(X,Y, train_size = 0.2, stratify = Y, random_state= 1)

#training the model

model = LogisticRegression()
model.fit(X_train,Y_train)

# model training accuracy

x_train_prediction = model.predict(X_train)
training_data_accuracy = accuracy_score(x_train_prediction,Y_train)

# model test accuracy

X_test_prediction = model.predict(X_test)
test_data_accuracy = accuracy_score(X_test_prediction, Y_test)

# making the prediction system

input_data = (0.0084,0.0153,0.0291,0.0432,0.0951,0.0752,0.0414,0.0259,0.0692,0.1753,0.1970,0.1167,0.1683,0.0814,0.2179,0.5121,0.7231,0.7776,0.6222,0.3501,0.3733,0.2622,0.3776,0.7361,0.8673,0.8223,0.7772,0.7862,0.5652,0.3635,0.3534,0.3865,0.3370,0.1693,0.2627,0.3195,0.1388,0.1048,0.1681,0.1910,0.1174,0.0933,0.0856,0.0951,0.0986,0.0956,0.0426,0.0407,0.0106,0.0179,0.0056,0.0236,0.0114,0.0136,0.0117,0.0060,0.0058,0.0031,0.0072,0.0045)
input_data_numpy_array = np.asarray(input_data)

input_data_reshape = input_data_numpy_array.reshape(1,-1)

prediction = model.predict(input_data_reshape)

if (prediction[0] == 'R'):
    print("The object is Rock")
else:
    print("The object is a Mine")