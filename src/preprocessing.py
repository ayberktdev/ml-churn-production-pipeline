import pandas as pd
from src.config import DATA_PATH, DROP_COLS,TARGET_COL,NUMERIC_COLS,CATEGORICAL_COLS,TEST_SIZE,RANDOM_STATE
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

def load_data(path=DATA_PATH):
    df = pd.read_csv(path)
    df["Total Charges"] = pd.to_numeric(df["Total Charges"],errors="coerce")
    df = df.drop(columns=DROP_COLS, errors="ignore")
    return df

def split_data():
    df = load_data()
    X = df.drop(columns=[TARGET_COL])
    y = df[TARGET_COL]
    return train_test_split(X,y,test_size=TEST_SIZE,random_state=RANDOM_STATE,stratify=y)

def build_preprocessor(numeric_cols,categorical_cols):
    numeric_transformer = Pipeline(steps=[("imputer",SimpleImputer(strategy="median")), ("scaler",StandardScaler())])
    categorical_transformer = Pipeline(steps=[("imputer",SimpleImputer(strategy="most_frequent")),("onehot",OneHotEncoder(handle_unknown="ignore"))])
    preprocessor = ColumnTransformer(transformers=[("num",numeric_transformer,numeric_cols),("cat",categorical_transformer,categorical_cols)])
    return preprocessor