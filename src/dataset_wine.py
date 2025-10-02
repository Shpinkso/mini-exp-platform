from __future__ import annotations

import io
import urllib.request as ur
import zipfile
from pathlib import Path

import pandas as pd

DEFAULT_URL = "https://archive.ics.uci.edu/static/public/186/wine+quality.zip"


class WineData:
    def __init__(self, data_dir: str = "./data"):
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.zip_path = self.data_dir / "wine_quality.zip"

    def fetch(self, url: str = DEFAULT_URL) -> Path:
        if not self.zip_path.exists():
            print(f"Downloading dataset to {self.zip_path} ...")
            with ur.urlopen(url) as resp:
                payload = resp.read()
            self.zip_path.write_bytes(payload)
        return self.zip_path

    def load(self) -> pd.DataFrame:
        # returns combined (red+white) with a 'type' column
        self.fetch()
        with zipfile.ZipFile(self.zip_path, "r") as zf:
            red = pd.read_csv(io.BytesIO(zf.read("winequality-red.csv")), sep=";")
            white = pd.read_csv(io.BytesIO(zf.read("winequality-white.csv")), sep=";")
        red["type"] = "red"
        white["type"] = "white"
        df = pd.concat([red, white], ignore_index=True)
        # target: quality >= 6 as positive class
        df["label"] = (df["quality"] >= 6).astype(int)
        df = df.drop(columns=["quality"])
        return df

    def split_xy(self, df: pd.DataFrame):
        X = df.drop(columns=["label"])
        y = df["label"].values
        # one-hot for 'type'
        X = pd.get_dummies(X, columns=["type"], drop_first=True)
        return X, y
