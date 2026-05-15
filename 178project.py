import numpy as np
import pandas as pd
import math
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression

seed = 1234
np.random.seed(seed)

try:
    data = pd.read_csv('data/diabetic_data.csv')

    data.drop(columns=["encounter_id", "patient_nbr"], inplace=True)
    x = data.drop("readmitted", axis=1).values
    y = data["readmitted"].values
    X_tr, X_te, y_tr, y_te = train_test_split(
        x, y, train_size=.75, shuffle=True, random_state=seed
    )

except Exception as e:
    print(e)
