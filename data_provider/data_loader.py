import os

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from torch.utils.data import Dataset

from utils.timefeatures import time_features


class Dataset_Custom(Dataset):
    def __init__(self, args, root_path, flag="train", size=None, features="S", data_path="", target="x",
                 scale=True, timeenc=0, freq="d", seasonal_patterns=None):
        self.args = args
        self.seq_len, self.label_len, self.pred_len = size if size is not None else (30, 14, 3)
        self.set_type = {"train": 0, "val": 1, "test": 2}[flag]
        self.features = features
        self.target = target
        self.scale = scale
        self.timeenc = timeenc
        self.freq = freq
        self.root_path = root_path
        self.data_path = data_path
        self.__read_data__()

    def __read_data__(self):
        self.scaler = StandardScaler()
        path = os.path.join(self.root_path, self.data_path)
        df_raw = pd.read_csv(path)
        df_raw.columns = [str(c).strip().lstrip("\ufeff") for c in df_raw.columns]
        if "date" not in df_raw.columns:
            raise ValueError(f"Column 'date' is required in {self.data_path}. Columns: {list(df_raw.columns)}")
        if self.target not in df_raw.columns:
            raise ValueError(f"Target column '{self.target}' not found in {self.data_path}. Columns: {list(df_raw.columns)}")

        cols = [c for c in df_raw.columns if c not in ["date", self.target]]
        df_raw = df_raw[["date"] + cols + [self.target]]
        n = len(df_raw)
        num_train = int(n * 0.7)
        num_test = int(n * 0.2)
        num_val = n - num_train - num_test
        border1s = [0, num_train - self.seq_len, n - num_test - self.seq_len]
        border2s = [num_train, num_train + num_val, n]
        border1 = max(0, border1s[self.set_type])
        border2 = border2s[self.set_type]

        if self.features in ["M", "MS"]:
            df_data = df_raw[[c for c in df_raw.columns if c != "date"]]
        elif self.features == "S":
            df_data = df_raw[[self.target]]
        else:
            raise ValueError(f"Unknown features mode: {self.features}")

        if self.scale:
            self.scaler.fit(df_data.iloc[border1s[0]:border2s[0]].values)
            data = self.scaler.transform(df_data.values)
        else:
            data = df_data.values

        stamp = pd.DataFrame({"date": pd.to_datetime(df_raw["date"].iloc[border1:border2].values)})
        if self.timeenc == 0:
            stamp["month"] = stamp.date.apply(lambda x: x.month)
            stamp["day"] = stamp.date.apply(lambda x: x.day)
            stamp["weekday"] = stamp.date.apply(lambda x: x.weekday())
            stamp["hour"] = stamp.date.apply(lambda x: x.hour)
            data_stamp = stamp.drop(["date"], axis=1).values
        else:
            data_stamp = time_features(pd.to_datetime(stamp["date"].values), freq=self.freq).transpose(1, 0)

        self.data_x = data[border1:border2].astype(np.float32)
        self.data_y = data[border1:border2].astype(np.float32)
        self.data_stamp = data_stamp.astype(np.float32)

    def __getitem__(self, index):
        s_begin = index
        s_end = s_begin + self.seq_len
        r_begin = s_end - self.label_len
        r_end = r_begin + self.label_len + self.pred_len
        return (
            self.data_x[s_begin:s_end],
            self.data_y[r_begin:r_end],
            self.data_stamp[s_begin:s_end],
            self.data_stamp[r_begin:r_end],
        )

    def __len__(self):
        return len(self.data_x) - self.seq_len - self.pred_len + 1

    def inverse_transform(self, data):
        return self.scaler.inverse_transform(data)


class Dataset_Axis_Pooled(Dataset):
    def __init__(self, args, root_path, flag="train", size=None, features="S", data_path="axis_manifest.csv",
                 target="x", scale=True, timeenc=0, freq="d", seasonal_patterns=None):
        self.args = args
        self.seq_len, self.label_len, self.pred_len = size if size is not None else (30, 14, 3)
        self.flag = flag
        self.set_type = {"train": 0, "val": 1, "test": 2}[flag]
        self.features = features
        self.target = target
        self.scale = scale
        self.timeenc = timeenc
        self.freq = freq
        self.root_path = root_path
        self.data_path = data_path
        self.scaler = StandardScaler()
        self.series = []
        self.sample_index = []
        self.sample_meta = []
        self.value_columns = None
        self.__read_data__()

    @staticmethod
    def _strip_columns(df):
        df = df.copy()
        df.columns = [str(c).strip().lstrip("\ufeff") for c in df.columns]
        return df

    @staticmethod
    def _find_date_col(columns):
        for col in columns:
            if str(col).lower() in ["date", "time", "timestamp"]:
                return col
        return columns[0]

    def _manifest_path(self):
        if os.path.isabs(self.data_path):
            return self.data_path
        return os.path.join(self.root_path, self.data_path)

    def _read_manifest(self):
        manifest_path = self._manifest_path()
        if not os.path.exists(manifest_path):
            raise FileNotFoundError(f"Axis-pooled manifest not found: {manifest_path}")
        manifest = self._strip_columns(pd.read_csv(manifest_path))
        if "point" not in manifest.columns or "csv_path" not in manifest.columns:
            raise ValueError(f"Manifest must contain point,csv_path. Got: {list(manifest.columns)}")
        base_dir = os.path.dirname(manifest_path)
        rows = []
        for _, row in manifest.iterrows():
            csv_path = str(row["csv_path"]).strip()
            if not os.path.isabs(csv_path):
                csv_path = os.path.join(base_dir, csv_path)
            rows.append({"point": str(row["point"]).strip(), "csv_path": csv_path})
        return rows

    def _split_borders(self, n):
        num_train = int(n * 0.7)
        num_test = int(n * 0.2)
        num_val = n - num_train - num_test
        border1s = [0, num_train - self.seq_len, n - num_test - self.seq_len]
        border2s = [num_train, num_train + num_val, n]
        return max(0, border1s[self.set_type]), border2s[self.set_type], border1s, border2s

    def _time_features(self, dates):
        stamp = pd.DataFrame({"date": pd.to_datetime(dates)})
        if self.timeenc == 0:
            stamp["month"] = stamp.date.apply(lambda x: x.month)
            stamp["day"] = stamp.date.apply(lambda x: x.day)
            stamp["weekday"] = stamp.date.apply(lambda x: x.weekday())
            stamp["hour"] = stamp.date.apply(lambda x: x.hour)
            return stamp.drop(["date"], axis=1).values
        return time_features(pd.to_datetime(stamp["date"].values), freq=self.freq).transpose(1, 0)

    def _value_columns_for(self, df, date_col, point, path):
        if self.target not in df.columns:
            raise ValueError(f"File for point {point} missing target '{self.target}'. Columns: {list(df.columns)}")
        if self.features == "S":
            cols = [self.target]
        elif self.features in ["M", "MS"]:
            cols = [c for c in df.columns if c != date_col]
            cols = [c for c in cols if c != self.target] + [self.target]
        else:
            raise ValueError(f"Dataset_Axis_Pooled only supports S, M, or MS. Got: {self.features}")
        if self.value_columns is None:
            self.value_columns = list(cols)
        elif list(cols) != list(self.value_columns):
            raise ValueError(f"Axis-pooled files must have consistent columns. Expected {self.value_columns}, got {cols}: {path}")
        return cols

    def __read_data__(self):
        manifest_rows = self._read_manifest()
        eval_points = str(getattr(self.args, "axis_eval_points", "") or "").strip()
        eval_points = {p.strip() for p in eval_points.split(",") if p.strip()}
        raw_series = []
        train_values = []
        for row in manifest_rows:
            path = row["csv_path"]
            df = self._strip_columns(pd.read_csv(path, sep=None, engine="python"))
            date_col = self._find_date_col(list(df.columns))
            value_cols = self._value_columns_for(df, date_col, row["point"], path)
            values = df[value_cols].apply(pd.to_numeric, errors="coerce").values.astype(np.float64)
            if not np.all(np.isfinite(values)):
                raise ValueError(f"Non-finite values found in {path}")
            dates = df[date_col].values
            n = len(values)
            if n < self.seq_len + self.pred_len + 2:
                raise ValueError(f"Point {row['point']} is too short: n={n}")
            border1, border2, border1s, border2s = self._split_borders(n)
            train_values.append(values[border1s[0]:border2s[0]])
            raw_series.append({"point": row["point"], "values": values, "dates": dates, "n": n})

        if self.scale:
            self.scaler.fit(np.concatenate(train_values, axis=0))

        for item in raw_series:
            if self.flag == "test" and eval_points and item["point"] not in eval_points:
                continue
            values = self.scaler.transform(item["values"]) if self.scale else item["values"].astype(np.float64)
            border1, border2, _, _ = self._split_borders(item["n"])
            data = values[border1:border2].astype(np.float32)
            stamp = self._time_features(item["dates"][border1:border2]).astype(np.float32)
            n_windows = len(data) - self.seq_len - self.pred_len + 1
            if n_windows <= 0:
                continue
            sid = len(self.series)
            self.series.append({"point": item["point"], "data": data, "stamp": stamp})
            for local_idx in range(n_windows):
                self.sample_index.append((sid, local_idx))
                self.sample_meta.append({"point": item["point"], "local_idx": local_idx})
        if not self.sample_index:
            raise RuntimeError(f"Axis-pooled dataset has no samples. flag={self.flag}, manifest={self._manifest_path()}")

    def __getitem__(self, index):
        sid, local_idx = self.sample_index[index]
        item = self.series[sid]
        s_begin = local_idx
        s_end = s_begin + self.seq_len
        r_begin = s_end - self.label_len
        r_end = r_begin + self.label_len + self.pred_len
        return (
            item["data"][s_begin:s_end],
            item["data"][r_begin:r_end],
            item["stamp"][s_begin:s_end],
            item["stamp"][r_begin:r_end],
        )

    def __len__(self):
        return len(self.sample_index)

    def inverse_transform(self, data):
        return self.scaler.inverse_transform(data)
