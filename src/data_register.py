import sys
import pandas as pd

EXPECTED = ["CustomerID","ProdTaken","Age","TypeofContact","CityTier","DurationOfPitch",
    "Occupation","Gender","NumberOfPersonVisiting","NumberOfFollowups","ProductPitched",
    "PreferredPropertyStar","MaritalStatus","NumberOfTrips","Passport","PitchSatisfactionScore",
    "OwnCar","NumberOfChildrenVisiting","Designation","MonthlyIncome"]

df = pd.read_csv("data/tourism.csv")
missing = [c for c in EXPECTED if c not in df.columns]
if missing:
    sys.exit(f"Validation failed. Missing columns: {missing}")

print("Validation passed")
print("Shape:", df.shape)
print("\nDtypes:\n", df.dtypes)
print("\nMissing values:\n", df.isna().sum())
print("\nTarget distribution:\n", df["ProdTaken"].value_counts(normalize=True))
print("\nSummary:\n", df.describe(include="all").T)
