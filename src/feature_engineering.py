import pandas as pd

# Example Feature Engineering

def feature_engineering(df):

    # Adding new feature
    df['total acidity'] = df['fixed acidity'] + df['volatile acidity']

    return df