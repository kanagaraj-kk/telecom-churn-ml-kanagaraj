import pandas as pd
from sklearn.preprocessing import StandardScaler


def preprocess_data(df):
    df = df.copy()


    df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
    df.dropna(inplace=True)

    df.drop('customerID', axis=1, inplace=True)

    df['Churn'] = df['Churn'].map({'Yes':1, 'No':0})


    cat_cols = df.select_dtypes(include='object').columns
    df = pd.get_dummies(df, columns=cat_cols, drop_first=True)

    scaler = StandardScaler()
    num_cols = ['tenure', 'MonthlyCharges', 'TotalCharges']
    df[num_cols] = scaler.fit_transform(df[num_cols])

    return df, scaler