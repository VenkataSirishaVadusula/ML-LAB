"""
Find-S algorithm. CSV expected: header row, attributes columns, last column target 'yes'/'no'.
Usage: python week01_find_s.py path/to/train.csv
If no file provided, runs a small built-in example.
"""
import sys
import pandas as pd

def find_s(df):
    attrs = df.columns[:-1]
    S = ['Ø'] * len(attrs)  # most specific
    for _, row in df.iterrows():
        if str(row.iloc[-1]).strip().lower() == 'yes':
            values = list(row.iloc[:-1].astype(str))
            if S[0] == 'Ø':
                S = values[:]  # initialize
            else:
                for i, v in enumerate(values):
                    if S[i] != v:
                        S[i] = '?'  # generalize
    return dict(zip(attrs, S))

if __name__ == "__main__":
    if len(sys.argv) > 1:
        df = pd.read_csv(sys.argv[1])
    else:
        df = pd.DataFrame([
            ['Sunny','Warm','Normal','Strong','Warm','Same','yes'],
            ['Sunny','Warm','High','Strong','Warm','Same','yes'],
            ['Rainy','Cold','High','Strong','Warm','Change','no'],
        ], columns=['Outlook','Temp','Humidity','Wind','Water','Forecast','Play'])
    print("Training data:\n", df)
    S = find_s(df)
    print("\nMost specific hypothesis (Find-S):")
    print(S)
