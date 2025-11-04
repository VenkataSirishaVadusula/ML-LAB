"""
Candidate Elimination (concept learning) for categorical attributes.
CSV: header, attributes, last column target 'yes'/'no'.
Usage: python week02_candidate_elimination.py [data.csv]
"""
import sys
import pandas as pd
from copy import deepcopy

def more_general(h1, h2):
    # h1 more general than or equal to h2?
    for a,b in zip(h1,h2):
        if a != '?' and (b == 'Ø' or a != b):
            return False
    return True

def candidate_elimination(df):
    attrs = df.columns[:-1]
    S = ['Ø'] * len(attrs)
    G = [['?'] * len(attrs)]
    for _, row in df.iterrows():
        x = list(map(str, row[:-1]))
        label = str(row.iloc[-1]).strip().lower()
        if label == 'yes':
            if S[0] == 'Ø':
                S = x[:]
            else:
                for i in range(len(S)):
                    if S[i] != x[i]:
                        S[i] = '?'
            G = [g for g in G if more_general(g, S)]
        else:
            newG = []
            for g in G:
                if more_general(g, x):
                    for i in range(len(g)):
                        if g[i] == '?':
                            if S[i] == 'Ø':
                                ng = g[:]
                                ng[i] = x[i]
                                newG.append(ng)
                            elif S[i] != x[i]:
                                ng = g[:]
                                ng[i] = S[i]
                                newG.append(ng)
                else:
                    newG.append(g)
            G = [g for g in newG if any(gj != 'Ø' for gj in g)]
    return S, G

if __name__ == "__main__":
    if len(sys.argv) > 1:
        df = pd.read_csv(sys.argv[1])
    else:
        df = pd.DataFrame([
            ['Sunny','Warm','Normal','Strong','yes'],
            ['Sunny','Warm','High','Strong','yes'],
            ['Rainy','Cold','High','Strong','no'],
            ['Sunny','Warm','High','Weak','yes'],
        ], columns=['Outlook','Temp','Humidity','Wind','Play'])
    print("Train:\n", df)
    S, G = candidate_elimination(df)
    print("\nS (most specific):", S)
    print("G (set of most general):")
    for g in G: print(g)
