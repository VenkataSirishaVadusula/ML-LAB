"""
One-hot encoding demo.
"""
import pandas as pd
from sklearn.preprocessing import OneHotEncoder

df = pd.DataFrame({
    'Color': ['Red','Blue','Green','Red'],
    'Size': ['S','M','L','S'],
    'Price': [10,20,15,10]
})
print("Original:\n", df)
# pandas
d = pd.get_dummies(df, columns=['Color','Size'])
print("\nPandas one-hot:\n", d)
# sklearn
enc = OneHotEncoder(sparse=False)
encoded = enc.fit_transform(df[['Color','Size']])
cols = enc.get_feature_names_out(['Color','Size'])
print("\nSklearn one-hot (columns):", cols)
print(encoded)
