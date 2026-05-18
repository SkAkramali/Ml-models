import pandas as pd

df = pd.DataFrame({
    "Name": ["Alice", "Bob", "Charlie"],
    "Age": [25, 30, 35],
    "City": ["New York", "Los Angeles", "Chicago"],
    "profession": ["Doctor", "Doctor", "Artist"],
    "salary": [70000, 120000, 50000]
})

# df.to_csv("people.csv", index=False)
# print(df.loc[1, "Name"])
# print(df.iloc[1, 0])
# print(df.iloc[:3, 0])

print(df.loc[(df.profession == "Doctor") & (df.salary > 10000)])