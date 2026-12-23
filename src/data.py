from datasets import load_dataset
import pandas as pd
from .config import DATASET_ID, DATASET_CONFIG

def stream_split(split, limit):
    ds=load_dataset(DATASET_ID, name=DATASET_CONFIG, split=split, streaming=True)
    rows=list(ds.take(limit))
    if not rows: raise ValueError(f'No rows returned for {DATASET_CONFIG}/{split}')
    df=pd.DataFrame(rows)
    df.columns=[str(c).strip() for c in df.columns]
    for c in df.select_dtypes(include='object').columns:
        df[c]=df[c].map(lambda x:x.strip() if isinstance(x,str) else x)
    return df
