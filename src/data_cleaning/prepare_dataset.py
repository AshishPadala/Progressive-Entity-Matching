import pandas as pd
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_DIR / "datasets" / "original" / "Abt-Buy"

# Load the three dataset files
abt = pd.read_csv(DATA_DIR / "Abt.csv", encoding="cp1252")
buy = pd.read_csv(DATA_DIR / "Buy.csv")
matches = pd.read_csv(DATA_DIR / "abt_buy_perfectMapping.csv")

# Display dataset information
print("\n--- ABT DATASET ---")
print("Shape:", abt.shape)
print("Columns:", abt.columns.tolist())
print(abt.head(3).to_string(index=False))

print("\n--- BUY DATASET ---")
print("Shape:", buy.shape)
print("Columns:", buy.columns.tolist())
print(buy.head(3).to_string(index=False))

print("\n--- GROUND TRUTH MATCHES ---")
print("Shape:", matches.shape)
print("Columns:", matches.columns.tolist())
print(matches.head(3).to_string(index=False))

print("\n--- EXISTING MISSING VALUES ---")

print("\nAbt missing values:")
print(abt.isnull().sum())

print("\nBuy missing values:")
print(buy.isnull().sum())

print("\nGround truth missing values:")
print(matches.isnull().sum())