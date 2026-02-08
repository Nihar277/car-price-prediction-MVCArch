import pandas as pd
import numpy as np

# Load the data
df = pd.read_csv('data/cars.csv')

cols_to_drop = [
    "Kms_Driven", "Color", "Service_History", "Insurance_Valid", "Ownership", "RTO", "Condition"
]

df_clean = df.drop(columns=cols_to_drop)
df_clean.to_csv("data/car_new.csv", index=False)