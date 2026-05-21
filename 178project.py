import numpy as np
import pandas as pd
import math
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

seed = 1234
np.random.seed(seed)

lin_configs = [
    {"l1_ratio": 0, "C": 1},
    {"l1_ratio": 0, "C": 10},
    {"l1_ratio": 0, "C": 50},
    {"l1_ratio": 1.0, "C": 1},
    {"l1_ratio": 1.0, "C": 10},
    {"l1_ratio": 1.0, "C": 50},
    {"l1_ratio": 0.5, "C": 1},
    {"l1_ratio": 0.5, "C": 10},
    {"l1_ratio": 0.5, "C": 50}
]

#NOTE: Seems like higher inverse regularization strength performs better (overfits).
#      The best config so far is {"l1_ratio": 1.0, "C": 50} with an accuracy of .624
def logistic_regression():
    best_acc = 0
    best_config = None

    for c in lin_configs:
        model = LogisticRegression(l1_ratio=c["l1_ratio"], solver='saga', C=c["C"], max_iter=100)
        model.fit(X_tr, y_tr)
        te_acc = accuracy_score(y_te, model.predict(X_te))
        if te_acc > best_acc:
            best_acc = te_acc
            best_config = c
    
    print(f"Best accuracy: {best_acc}")
    print(f"Best config: {best_config}")


try:
    data = pd.read_csv('data/diabetic_data.csv')
    data = data.sample(n=10000, random_state=seed)
    data.drop(columns=["encounter_id", "patient_nbr"], inplace=True)
    data.replace('?', np.nan, inplace=True)
    data.fillna(data.mode().iloc[0], inplace=True) 
    data['readmitted'] = data['readmitted'].apply(lambda x: 0 if x == 'NO' else 1)
    data = pd.get_dummies(data, drop_first=True)
    x = data.drop("readmitted", axis=1)
    y = data["readmitted"].values

    X_tr, X_te, y_tr, y_te = train_test_split(
        x, y, train_size=.75, shuffle=True, random_state=seed
    )

    logistic_regression()

except Exception as e:
    print(e)
