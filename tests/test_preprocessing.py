import numpy as np
from src.config import NUMERIC_COLS, CATEGORICAL_COLS
from src.preprocessing import split_data, build_preprocessor

X_train, X_test,y_train,y_test= split_data()
preprocessor = build_preprocessor(NUMERIC_COLS,CATEGORICAL_COLS)
X_train_processed = preprocessor.fit_transform(X_train)
X_test_processed = preprocessor.transform(X_test)
assert X_train_processed.shape[0] == X_train.shape[0]
assert X_test_processed.shape[0] == X_test.shape[0]
assert X_train_processed.shape[1] == X_test_processed.shape[1]
assert not np.isnan(X_train_processed).any() 
assert not np.isnan(X_test_processed).any()


def test_unknown_category_does_not_crash():
    X_train,X_test,_,_ = split_data()
    preprocessor = build_preprocessor(NUMERIC_COLS,CATEGORICAL_COLS)
    preprocessor.fit(X_train)
    sample = X_test.iloc[:1].copy()
    sample["Contract"] = "Unknown-Plan" 
    transformed = preprocessor.transform(sample)
    assert transformed.shape[0] == 1