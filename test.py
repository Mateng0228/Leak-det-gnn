import pandas as pd
import numpy as np
from pathlib import Path


if __name__ == "__main__":
    data_path = Path("data/raw/L-TOWN/2018_Leakages.csv")
    leak_df = pd.read_csv(data_path, sep=";", decimal=",", parse_dates=True, index_col=0)
    leak_df = leak_df.apply(pd.to_numeric, errors = "coerce")
    min_flows = leak_df.where(leak_df != 0.0).min().tolist()
    max_flows = leak_df.max().tolist()
    print(min_flows)
    print(max_flows)
