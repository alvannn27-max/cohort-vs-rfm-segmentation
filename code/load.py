import pandas as pd, time
t=time.time()
xl = pd.read_excel('data/ori/online_retail_II.xlsx', sheet_name=None, engine='openpyxl')
print({k:v.shape for k,v in xl.items()}, round(time.time()-t))
df = pd.concat(xl.values(), ignore_index=True)
df.to_pickle('data/ori.pkl')
print(df.dtypes); print(df.head(3))
