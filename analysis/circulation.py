"""
Compute newspaper-image circulation from repeated-image IDs.

Publisher circulation:
    m_h = number of distinct publishers containing image h

Temporal circulation:
    m_h = number of distinct time buckets containing image h
    (e.g. weeks or months)

Issue circulation:
    Combines both Publisher and Temporal
    i.e. m_h = number of distinct publisher + time buckets containing image h

In both cases:
    circulation_h = log(m_h / mean(m))
where mean(m) is the mean count across unique image IDs in the analysis set.

Rows should represent image appearances/crops. Repeated appearances within
the same issue/publisher/time bucket count once for the relevant measure.
"""

import numpy as np
import pandas as pd


def _issue_key(df, issue_col=None, publisher_col="lccn", date_col="publication_date"):
    if issue_col and issue_col in df.columns:
        return df[issue_col].astype("string")
    if publisher_col in df.columns and date_col in df.columns:
        return (
            df[publisher_col].astype("string").fillna("unknown")
            + "|"
            + pd.to_datetime(df[date_col], errors="coerce").dt.strftime("%Y-%m-%d").fillna("unknown")
        )
    raise ValueError(
        "Provide issue_col, or both publisher_col and date_col to construct issue IDs."
    )


def compute_publisher_circulation(
    metadata,
    image_id_col="image_id",
    publisher_col="lccn",
):
    """
    Count distinct publishers for each repeated image ID.
    Prefer LCCN as a stable publisher identifier; fallback to publisher name.
    """
    df = metadata.copy()
    if image_id_col not in df:
        raise ValueError(f"Missing {image_id_col}")
    if publisher_col not in df:
        if "publisher" in df:
            publisher_col = "publisher"
        else:
            raise ValueError("Need lccn or publisher column.")

    valid = df.dropna(subset=[image_id_col, publisher_col]).copy()
    counts = (
        valid.groupby(image_id_col)[publisher_col]
        .nunique()
        .rename("publisher_count")
        .reset_index()
    )
    mean_count = counts["publisher_count"].mean()
    counts["publisher_circulation"] = np.log(
        counts["publisher_count"] / mean_count
    )
    return counts


def compute_temporal_circulation(
    metadata,
    image_id_col="image_id",
    date_col="publication_date",
    frequency="W",
):
    """
    Count distinct time buckets containing each image.
    frequency examples: 'D' (day), 'W' (week), 'M' (month).
    """
    df = metadata.copy()
    if image_id_col not in df:
        raise ValueError(f"Missing {image_id_col}")
    if date_col not in df:
        raise ValueError(f"Missing {date_col}")

    df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
    df = df.dropna(subset=[image_id_col, date_col]).copy()
    df["time_bucket"] = df[date_col].dt.to_period(frequency).astype(str)

    counts = (
        df.groupby(image_id_col)["time_bucket"]
        .nunique()
        .rename("time_bucket_count")
        .reset_index()
    )
    mean_count = counts["time_bucket_count"].mean()
    counts["temporal_circulation"] = np.log(
        counts["time_bucket_count"] / mean_count
    )
    return counts


def compute_issue_circulation(
    metadata,
    image_id_col="image_id",
    issue_col=None,
    publisher_col="lccn",
    date_col="publication_date",
):
    """
    Count distinct source issues containing each image. This is closest to
    the screenshot's 'distinct issues containing image h' definition.
    """
    df = metadata.copy()
    if image_id_col not in df:
        raise ValueError(f"Missing {image_id_col}")
    df["_issue_key"] = _issue_key(
        df, issue_col=issue_col,
        publisher_col=publisher_col,
        date_col=date_col,
    )
    counts = (
        df.dropna(subset=[image_id_col])
        .groupby(image_id_col)["_issue_key"]
        .nunique()
        .rename("issue_count")
        .reset_index()
    )
    mean_count = counts["issue_count"].mean()
    counts["issue_circulation"] = np.log(counts["issue_count"] / mean_count)
    return counts
