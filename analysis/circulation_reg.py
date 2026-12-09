"""
Relate image-level surprisal to image-level circulation.

Important: each image_id should contribute one row to the regression. By default,
the earliest appearance's surprisal is used (the novelty of the image when it
first enters the observed newspaper corpus). Set aggregation="mean" to use the
mean surprisal across all its appearances instead.
"""

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import pearsonr


# Recurring layout elements (puzzles, mastheads, strips) repeat by design,
# not because they spread; they are left out of the regression by default.
DEFAULT_EXCLUDED_CATEGORIES = (
    "Crossword and Word Puzzles",
    "Headers, Banners and Maps",
    "Comic Strips and Comic Pages",
)


def add_control_features(df, min_publisher_images=30, page_height_quantile=0.95):
    """
    Derive appearance-level control variables for the regression:

    - log_area: log of the crop's bounding-box area in pixels (prominence)
    - front_page: 1 if the image appears on page 1
    - y_position: vertical centre of the crop relative to the page height,
      0 = top, 1 = bottom. Page scans are not stored, so the page height is
      estimated per publisher: the lowest crop edge on each page, taken at
      page_height_quantile across that publisher's pages.
    - month: publication month, as a categorical label
    - publisher_grouped: publisher, with those under min_publisher_images
      merged into "Other" (single-image dummies break HC3 standard errors)
    """
    out = df.copy()
    area = (out["x2"] - out["x1"]) * (out["y2"] - out["y1"])
    out["log_area"] = np.log(area.where(area > 0))
    out["front_page"] = (out["page_number"] == 1).astype(int)

    page_bottom = out.groupby(["publisher", "source_filename"])["y2"].max()
    page_height = page_bottom.groupby(level="publisher").quantile(
        page_height_quantile
    )
    y_centre = (out["y1"] + out["y2"]) / 2
    out["y_position"] = (
        y_centre / out["publisher"].map(page_height)
    ).clip(0, 1)

    dates = pd.to_datetime(out["publication_date"], errors="coerce")
    out["month"] = dates.dt.strftime("%m")
    counts = out["publisher"].value_counts()
    small = counts[counts < min_publisher_images].index
    out["publisher_grouped"] = out["publisher"].where(
        ~out["publisher"].isin(small), "Other"
    )
    return out


def _exclude_images_by_category(
    appearance, exclude_categories, category_col, image_id_col, date_col
):
    """
    Drop every appearance of images whose first appearance falls in one of
    exclude_categories, so all appearances of an image leave together.
    """
    if category_col not in appearance:
        raise ValueError(f"Missing metadata column: {category_col}")
    first = (
        appearance.assign(
            _date=pd.to_datetime(appearance[date_col], errors="coerce")
        )
        .sort_values("_date")
        .drop_duplicates(image_id_col, keep="first")
    )
    excluded_ids = first.loc[
        first[category_col].isin(exclude_categories), image_id_col
    ]
    print(
        f"Excluded {len(excluded_ids):,} images in categories: "
        f"{', '.join(exclude_categories)}"
    )
    return appearance[~appearance[image_id_col].isin(excluded_ids)]


def correlation_and_regression(
    metadata,
    circulation_table,
    circulation_col,
    image_id_col="image_id",
    surprisal_cols=(
        "kde_full_3d",
        "kde_full_7d",
        "kde_full_30d",
        "softmax_full_3d",
        "softmax_full_7d",
        "softmax_full_30d",
        ),
    control_cols=(),
    aggregation="first",
    date_col="publication_date",
    exclude_categories=(),
    category_col="visual_category",
):
    if aggregation not in {"first", "mean"}:
        raise ValueError("aggregation must be 'first' or 'mean'")

    required_circ = [image_id_col, circulation_col]
    missing = [c for c in required_circ if c not in circulation_table]
    if missing:
        raise ValueError(f"Missing circulation columns: {missing}")

    required_meta = [image_id_col, *surprisal_cols, *control_cols]
    if aggregation == "first":
        required_meta.append(date_col)
    missing = [c for c in required_meta if c not in metadata]
    if missing:
        raise ValueError(f"Missing metadata columns: {missing}")

    appearance = metadata.copy()

    if exclude_categories:
        appearance = _exclude_images_by_category(
            appearance, exclude_categories, category_col, image_id_col, date_col
        )

    if aggregation == "first":
        appearance[date_col] = pd.to_datetime(
            appearance[date_col], errors="coerce"
        )
        appearance = appearance.sort_values(date_col)
        # One row per visual image identity: first observed appearance.
        image_level = appearance.drop_duplicates(image_id_col, keep="first")
        # Keep only requested columns; controls are taken from first appearance.
        image_level = image_level[
            [image_id_col, *surprisal_cols, *control_cols]
        ]
    else:
        # Mean surprisal per image; numeric controls are averaged. Categorical
        # controls should instead be handled with aggregation="first".
        image_level = (
            appearance.groupby(image_id_col, as_index=False)[
                list(surprisal_cols) + list(control_cols)
            ].mean(numeric_only=True)
        )

    circ_level = circulation_table[
        [image_id_col, circulation_col]
    ].drop_duplicates(image_id_col)

    merged = image_level.merge(circ_level, on=image_id_col, how="inner")

    correlations = []
    for col in surprisal_cols:
        sample = merged[[col, circulation_col]].replace(
            [np.inf, -np.inf], np.nan
        ).dropna()
        if len(sample) < 3:
            r, p = np.nan, np.nan
        else:
            r, p = pearsonr(sample[col], sample[circulation_col])
        correlations.append({
            "surprisal": col,
            "n_images": len(sample),
            "pearson_r": r,
            "p_value": p,
        })

    models = {}
    predictor_sets = [(col,) for col in surprisal_cols]
    if len(surprisal_cols) > 1:
        predictor_sets.append(tuple(surprisal_cols))

    for predictors in predictor_sets:
        use_cols = [circulation_col, *predictors, *control_cols]
        sample = merged[use_cols].replace(
            [np.inf, -np.inf], np.nan
        ).dropna()

        if len(sample) <= len(predictors) + len(control_cols) + 1:
            continue

        X = sample[list(predictors) + list(control_cols)].copy()
        X = pd.get_dummies(X, drop_first=True, dtype=float)
        X = sm.add_constant(X, has_constant="add")
        y = sample[circulation_col].astype(float)

        key = " + ".join(predictors)
        models[key] = sm.OLS(y, X).fit(cov_type="HC3")

    return merged, pd.DataFrame(correlations), models
