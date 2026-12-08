from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "raw" / "Telco_churn.csv"
TARGET_COL = "Churn Value"
DROP_COLS = [
    "CustomerID",
    "Count",
    "Country",
    "State",
    "Lat Long",
    "City",
    "Zip Code",
    "Churn Label",
    "Churn Score",
    "Churn Reason",
    "CLTV",
]
NUMERIC_COLS = [
    "Tenure Months",
    "Monthly Charges",
    "Total Charges",
    "Latitude",
    "Longitude",
]
CATEGORICAL_COLS = [
    "Gender",
    "Senior Citizen",
    "Partner",
    "Dependents",
    "Phone Service",
    "Multiple Lines",
    "Internet Service",
    "Online Security",
    "Online Backup",
    "Device Protection",
    "Tech Support",
    "Streaming TV",
    "Streaming Movies",
    "Contract",
    "Paperless Billing",
    "Payment Method",
]
TEST_SIZE = 0.2  # %20 test, %80 train
RANDOM_STATE = 42
