import json
import os

import pandas as pd


def get_raw_values(raw_value):
    j = json.loads(raw_value)

    imp = j["bidRequest"]["imp"][0]
    device = j["bidRequest"]["device"]

    bidfloor = imp["bidfloor"]
    instl = imp["instl"]
    secure = imp["secure"]

    format = None
    imp_w = None
    imp_h = None
    if "video" in imp.keys():
        format = "video"
        imp_h = imp["video"]["h"]
        imp_w = imp["video"]["w"]
    elif "banner" in imp.keys():
        format = "banner"
        imp_h = imp["banner"]["h"]
        imp_w = imp["banner"]["w"]
    elif "native" in imp.keys():
        format = "native"

    country = device["geo"]["country"]
    os = device["os"]
    os_version = device["osv"]
    device_type = device["devicetype"]
    connection_type = device["connectiontype"]
    make = device["make"]
    language = device["language"]
    carrier = device["carrier"]
    iab_cat_top = j["bidRequest"]["app"]["cat"][0]

    return pd.Series({
        "id": j["exchangeID"],
        "bidfloor": bidfloor,
        "ad_format": format,
        "is_interstitial": instl,
        "secure": secure,
        "imp_w": imp_w,
        "imp_h": imp_h,
        "country": country,
        "os": os,
        "os_version": os_version,
        "device_type": device_type,
        "connection_type": connection_type,
        "make": make,
        "language": language,
        "carrier": carrier,
        "iab_cat_top": iab_cat_top,
    })


def top_n_others(df, col, n=50):
    s = df[col].astype("string").fillna("unknown")
    top_values = (
        s.value_counts(dropna=False)
         .head(n)
         .index
    )
    df[col] = (
        s.where(s.isin(top_values), "Other")
         .astype("category")
    )
    return df




