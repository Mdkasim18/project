import pandas as pd

df = pd.read_csv("data/cleaned_styles.csv")

print("Total rows:", len(df))
print("Unique articleTypes:\n")
print(sorted(df["articleType"].unique()))

print("\nGender distribution:\n")
print(df["gender"].value_counts())