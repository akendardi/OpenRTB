import glob
import os
import pandas as pd
from src.features import get_raw_values

def optimize_types(df):

    int8_cols = [
        "is_interstitial",
        "secure",
        "hour_of_day",
        "day_of_week",
        "is_weekend",
        "is_night",
        "target",
    ]

    for col in int8_cols:
        if col in df.columns:
            df[col] = (
                df[col]
                .fillna(0)
                .astype("int8")
            )

    float32_cols = [
        "bidfloor",
    ]

    for col in float32_cols:
        if col in df.columns:
            df[col] = (
                pd.to_numeric(df[col], errors="coerce")
                .astype("float32")
            )

    category_cols = [
        "ad_format",
        "country",
        "os",
        "os_version",
        "device_type",
        "connection_type",
        "make",
        "language",
        "carrier",
        "iab_cat_top",
        "ssp_slug",
        "dsp_slug",
    ]

    for col in category_cols:
        if col in df.columns:
            df[col] = (
                df[col]
                .astype("string")
                .fillna("unknown")
                .astype("category")
            )

    return df

def make_request_features_batches(
    requests_path,
    output_dir="data/request_features",
    chunksize=100_000
):
    os.makedirs(output_dir, exist_ok=True)

    for i, chunk in enumerate(pd.read_csv(requests_path, chunksize=chunksize)):
        save_path = f"{output_dir}/part_{i:04d}.parquet"

        if os.path.exists(save_path):
            print(f"skip existing {save_path}")
            continue

        features = chunk["raw_value"].apply(get_raw_values)

        batch = pd.concat(
            [
                chunk[["exchange_id", "ssp_slug", "timestamp"]].reset_index(drop=True),
                features.reset_index(drop=True)
            ],
            axis=1
        )

        batch["timestamp"] = pd.to_datetime(batch["timestamp"], utc=True)

        batch["hour_of_day"] = batch["timestamp"].dt.hour.astype("int8")
        batch["day_of_week"] = batch["timestamp"].dt.dayofweek.astype("int8")

        batch["is_weekend"] = (
            batch["day_of_week"]
            .isin([5, 6])
            .astype("int8")
        )

        batch["is_night"] = (
            (
                (batch["hour_of_day"] >= 21) |
                (batch["hour_of_day"] < 6)
            )
            .astype("int8")
        )

        batch = batch.drop(columns=["id"], errors="ignore")

        batch.to_parquet(
            save_path,
            index=False
        )

        batch = optimize_types(batch)

        print(f"saved request features {i}, shape={batch.shape}")


ACTIVE_DSPS = [
    "yabbi-mp-appodeal",
    "tele2-demand",
    "yabbi-opera",
    "yabbi-bigo",
    "topon",
]


def make_response_batches_by_dsp(
    request_features_dir,
    responses_path,
    output_dir="data/response_by_dsp",
    active_dsps=ACTIVE_DSPS
):
    os.makedirs(output_dir, exist_ok=True)

    responses = pd.read_csv(responses_path)

    files = sorted(
        glob.glob(f"{request_features_dir}/*.parquet")
    )

    for dsp in active_dsps:
        dsp_dir = f"{output_dir}/{dsp}"

        os.makedirs(dsp_dir, exist_ok=True)

        answered = (
            responses.loc[
                responses["dsp_slug"] == dsp,
                ["exchange_id"]
            ]
            .drop_duplicates()
        )

        answered["target"] = 1

        for i, file in enumerate(files):
            save_path = f"{dsp_dir}/part_{i:04d}.parquet"

            if os.path.exists(save_path):
                print(f"skip existing {save_path}")
                continue

            base = pd.read_parquet(file)

            batch = base.merge(
                answered,
                on="exchange_id",
                how="left"
            )

            batch["target"] = (
                batch["target"]
                .fillna(0)
                .astype("int8")
            )

            batch["dsp_slug"] = dsp

            batch.to_parquet(
                save_path,
                index=False
            )

            print(
                f"saved dsp={dsp}, "
                f"batch={i}, "
                f"shape={batch.shape}"
            )

        print(f"finished dsp={dsp}")





def load_response_dataset(
    dsp=None,
    base_dir="data/response_by_dsp",
    sort_by_time=True,
):
    if dsp is None:
        files = sorted(
            glob.glob(f"{base_dir}/*/*.parquet")
        )
    elif isinstance(dsp, str):
        files = sorted(
            glob.glob(f"{base_dir}/{dsp}/*.parquet")
        )
    elif isinstance(dsp, (list, tuple, set)):
        files = []
        for dsp_name in dsp:
            files.extend(
                glob.glob(f"{base_dir}/{dsp_name}/*.parquet")
            )
        files = sorted(files)
    else:
        raise ValueError(
            "dsp must be None, str, or list-like"
        )
    if len(files) == 0:
        raise ValueError("No parquet files found")
    dfs = []
    for file in files:
        df = pd.read_parquet(file)
        dfs.append(df)
    result = pd.concat(
        dfs,
        ignore_index=True
    )
    if sort_by_time and "timestamp" in result.columns:
        result = (
            result
            .sort_values("timestamp")
            .reset_index(drop=True)
        )
    return optimize_types(result)

def temporal_split(df):
    n = len(df)

    train = df.iloc[:int(n * 0.70)]
    val = df.iloc[int(n * 0.70):int(n * 0.85)]
    test = df.iloc[int(n * 0.85):]

    return train, val, test