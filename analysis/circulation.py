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

def _compute_expanding_circulation(
    metadata,
    measure_col,
    count_col,
    circulation_col,
    image_id_col="image_id",
    date_col="publication_date",
):
    """
    Calculate expanding-window circulation for each image appearance.

    For an appearance at date t, only appearances satisfying

        publication_date <= t

    are included.

    The window expands from the beginning of the dataset to date t.

    The mean circulation denominator is calculated across all unique
    image IDs observed up to and including t.

    Returns one row per original appearance.
    """
    df = metadata.copy()

    required = [image_id_col, date_col, measure_col]
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    df[date_col] = pd.to_datetime(df[date_col], errors="coerce")

    valid = df.dropna(subset=[image_id_col, date_col]).copy()

    snapshots = []

    for reference_date, current_appearances in valid.groupby(date_col):
        # Expanding window: all appearances from the start of the dataset until current date (inclusive)
        window = valid[valid[date_col] <= reference_date]

        counts = (
            window.groupby(image_id_col)[measure_col]
            .nunique()
            .rename(count_col)
        )

        # Mean across all unique image IDs observed up to this date.
        mean_count = counts.mean()
        snapshot = counts.reset_index()
        snapshot[circulation_col] = np.log(snapshot[count_col] / mean_count)
        snapshot["mean_circulation_count"] = mean_count
        snapshot["window_start"] = valid[date_col].min()
        snapshot["window_end"] = reference_date

        # Only retain images appearing on the current reference date.
        current_ids = current_appearances[image_id_col].drop_duplicates()

        snapshot = snapshot[snapshot[image_id_col].isin(current_ids)]
        snapshot[date_col] = reference_date
        snapshots.append(snapshot)

    if snapshots:
        expanding_scores = pd.concat(snapshots, ignore_index=True)
    else:
        expanding_scores = pd.DataFrame(
            columns=[
                image_id_col,
                date_col,
                count_col,
                circulation_col,
                "mean_circulation_count",
                "window_start",
                "window_end",
            ]
        )

    # Merge scores back onto the original appearance-level metadata.
    output = df.merge(
        expanding_scores,
        on=[image_id_col, date_col],
        how="left",
        validate="many_to_one",
    )

    return output


def compute_publisher_circulation(
    metadata,
    image_id_col="image_id",
    publisher_col="lccn",
    date_col="publication_date",
):
    """
    Count distinct publishers containing each image up to each appearance date.
    """
    df = metadata.copy()

    if publisher_col not in df.columns:
        if "publisher" in df.columns:
            publisher_col = "publisher"
        else:
            raise ValueError("Need lccn or publisher column.")

    return _compute_expanding_circulation(
        metadata=df,
        measure_col=publisher_col,
        count_col="publisher_count",
        circulation_col="publisher_circulation",
        image_id_col=image_id_col,
        date_col=date_col,
    )


def compute_temporal_circulation(
    metadata,
    image_id_col="image_id",
    date_col="publication_date",
    frequency="W",
):
    """
    Count distinct time buckets containing each image up to each appearance date.
    frequency examples: 'D' (day), 'W' (week), 'M' (month)
    """
    df = metadata.copy()

    if date_col not in df.columns:
        raise ValueError(f"Missing {date_col}")

    df[date_col] = pd.to_datetime(df[date_col], errors="coerce")

    df["time_bucket"] = (
        df[date_col].dt.to_period(frequency).astype(str)
    )

    return _compute_expanding_circulation(
        metadata=df,
        measure_col="time_bucket",
        count_col="time_bucket_count",
        circulation_col="temporal_circulation",
        image_id_col=image_id_col,
        date_col=date_col,
    )


def compute_issue_circulation(
    metadata,
    image_id_col="image_id",
    issue_col=None,
    publisher_col="lccn",
    date_col="publication_date",
):
    """
    Proxy for publication: distinct publisher + publication date
    i.e. per publisher per date
    Count distinct newspaper issues containing each image up to each appearance date.
    """
    df = metadata.copy()

    if image_id_col not in df.columns:
        raise ValueError(f"Missing {image_id_col}")

    df["_issue_key"] = _issue_key(
        df,
        issue_col=issue_col,
        publisher_col=publisher_col,
        date_col=date_col,
    )

    return _compute_expanding_circulation(
        metadata=df,
        measure_col="_issue_key",
        count_col="issue_count",
        circulation_col="issue_circulation",
        image_id_col=image_id_col,
        date_col=date_col,
    )

