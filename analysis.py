from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import pandas as pd

file = "data/spokane_edges.csv"

def preprocessing(file):
    #Data Preprocessing: Converting CSV to Array
    df = pd.read_csv(file)

    #Dropping u and v columns, don't need highway id in learning
    df = df.drop(colums=["u", "v"])

    #X and Y datasets: X is parameters, Y is travel time
    X = df.drop(columns=["travel_time"])
    y = df["travel_time"]

    #Split dataset: 60/20/20; Training/Validation/Test
    X_temp, X_test, y_temp, y_test = train_test_split(X,y,test_size=0.2, random_state=42, stratify=y)

    X_train, X_vali, y_train, y_vali = train_test_split(X_temp, y_temp, train_size=.75, random_state=42, stratify=y_temp)

    #Added scalers.
    scaler = StandardScaler()

    scaler.fit(X_train)
    X_train_scaled = scaler.transform(X_train)
    X_val_scaled = scaler.transform(X_vali)
    X_test_scaled = scaler.transform(X_test)
    return X_train_scaled, y_train, X_val_scaled, y_vali, X_test_scaled, y_test

def learning(file):
    X_train_scaled, y_train, X_val_scaled, y_vali, X_test_scaled, y_test = preprocessing(file)
    
