import pandas as pd

df = pd.read_csv("virat-kohli-international-Cricket-Centuries.csv")

# print(df.head())
print(df[(df.Ground == "Away") & (df.Result == "Won")].shape[0])

print(df.loc[:18, ["Runs", "Ground", "Result"]])

print(df.loc[(df.Ground == "Away") & (df.Result == "Won"), ["Runs", "Ground", "Result"]])

print(df.iloc[:19, [1, 3, 4]])