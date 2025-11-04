"""
Categorical encoding demo: label encoding and simple target encoding (mean target).
"""
import pandas as pd
from sklearn.preprocessing import LabelEncoder

df = pd.DataFrame({
    'City': ['A','B','A','C','B','A'],
    'Feature': [1,2,3,4,5,6],
    'Target': [0,1,0,1,1,0]
})
print("Original:\n", df)
# Label encoding
le = LabelEncoder()
df['City_LE'] = le.fit_transform(df['City'])
print("\nLabel encoded:\n", df[['City','City_LE']])
# Target encoding (mean target per category)
target_mean = df.groupby('City')['Target'].mean().to_dict()
df['City_TEnc'] = df['City'].map(target_mean)
print("\nTarget encoding:\n", df[['City','City_TEnc']])
