import pandas as pd 


df = pd.read_csv("15kphiusiil_subset.csv", index_col=False)

df = df[df['label']==1]
df = df.sample(n=5000)


df.to_csv("5kmalicious.csv")