import pandas as pd


def add_features(df):
    df = df.copy()


    df['AvgMonthlySpend'] = df['TotalCharges'] / (df['tenure'] + 0.01)

    df['TenureBucket'] = pd.cut(df['tenure'],
                                bins=[-1, -0.5, 0.5, 3],
                                labels=['New', 'Medium', 'Loyal'])


    df = pd.get_dummies(df, columns=['TenureBucket'], drop_first=True)
    return df