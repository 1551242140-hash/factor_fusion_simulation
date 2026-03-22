from typing import Any, Dict, List, Optional

import pandas as pd


class ResultCollector:
    """
    收集实验结果，便于最后汇总成表。
    """

    def __init__(self):
        self.records: List[Dict[str, Any]] = []

    def add_record(
        self,
        model_name: str,
        market_scenario: str,
        factor_scenario: str,
        seed: int,
        metrics: Dict[str, Any],
        extra_info: Optional[Dict[str, Any]] = None,
    ) -> None:
        row = {
            "model_name": model_name,
            "market_scenario": market_scenario,
            "factor_scenario": factor_scenario,
            "seed": seed,
        }
        row.update(metrics)

        if extra_info is not None:
            row.update(extra_info)

        self.records.append(row)

    def to_dataframe(self) -> pd.DataFrame:
        if not self.records:
            return pd.DataFrame()
        return pd.DataFrame(self.records)

    def summary(
        self,
        by: Optional[List[str]] = None,
    ) -> pd.DataFrame:
        df = self.to_dataframe()
        if df.empty:
            return df

        if by is None:
            by = ["model_name", "market_scenario", "factor_scenario"]

        metric_cols = [
            c for c in df.columns
            if c not in set(by + ["seed"])
            and pd.api.types.is_numeric_dtype(df[c])
        ]

        summary_df = (
            df.groupby(by)[metric_cols]
            .agg(["mean", "std"])
            .reset_index()
        )

        summary_df.columns = [
            "_".join(col).strip("_") if isinstance(col, tuple) else col
            for col in summary_df.columns.values
        ]
        return summary_df

    def clear(self) -> None:
        self.records = []