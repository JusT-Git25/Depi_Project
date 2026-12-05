import pandas as pd

def load_clean_data(path="cardio_train.csv"):
    df = pd.read_csv(path, sep=";")
    df["age"] = df["age"] / 365.25
    df = df.drop(columns=["id"])

    n = len(df)
    df = df.drop_duplicates()
    print(f"Duplicates removed: {n - len(df)}")

    n = len(df)
    df = df[
        df["ap_hi"].between(50, 250)
        & df["ap_lo"].between(30, 200)
        & (df["ap_hi"] > df["ap_lo"])
        & df["height"].between(100, 220)
        & df["weight"].between(30, 150)
    ]
    print(f"Rows removed by cleaning: {n - len(df)}")

    X = df.drop(columns=["cardio"])
    y = df["cardio"]
    return X, y