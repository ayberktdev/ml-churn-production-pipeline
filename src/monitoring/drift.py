from pathlib import Path
from typing import Any

import pandas as pd
from evidently import Report
from evidently.presets import DataDriftPreset


def compute_drift_report(
    reference_df: pd.DataFrame,
    current_df: pd.DataFrame,
    output_html_path: Path | None = None,
) -> dict[str, Any]:
    """Run Evidently DataDriftPreset and return a structured drift summary."""
    common_cols = [c for c in reference_df.columns if c in current_df.columns]
    ref = reference_df[common_cols].copy()
    cur = current_df[common_cols].copy()

    report = Report(metrics=[DataDriftPreset()])
    snapshot = report.run(reference_data=ref, current_data=cur)

    if output_html_path is not None:
        output_html_path.parent.mkdir(parents=True, exist_ok=True)
        snapshot.save_html(str(output_html_path))

    result = snapshot.dict()
    drifted_count = 0
    total_cols = len(common_cols)
    share = 0.0

    for metric in result.get("metrics", []):
        value = metric.get("value")
        if isinstance(value, dict) and "count" in value and "share" in value:
            drifted_count = int(value["count"])
            share = float(value["share"])
            break

    return {
        "drift_detected": drifted_count > 0,
        "drifted_columns": drifted_count,
        "total_columns": total_cols,
        "share_of_drifted_columns": round(share, 4),
    }
