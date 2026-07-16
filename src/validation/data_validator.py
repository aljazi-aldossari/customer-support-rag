from __future__ import annotations

import sys
from pathlib import Path

import great_expectations as gx
import pandas as pd

# Allow this file to import from src when run directly.
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config.settings import RAW_DATA_PATH


VALIDATION_OUTPUT_DIR = Path("data/validation")
VALID_OUTPUT_PATH = VALIDATION_OUTPUT_DIR / "valid_tickets.csv"
QUARANTINE_OUTPUT_PATH = VALIDATION_OUTPUT_DIR / "quarantine_tickets.csv"

VALID_PRIORITIES = ["Low", "Medium", "High"]
VALID_STATUSES = ["Open", "In Progress", "Resolved", "Closed"]


def load_data() -> pd.DataFrame:
    """Load and normalize the raw customer-support dataset."""

    df = pd.read_csv(RAW_DATA_PATH)

    df.columns = (
        df.columns.astype(str)
        .str.strip()
        .str.lower()
        .str.replace(" ", "_", regex=False)
        .str.replace("-", "_", regex=False)
    )

    df = df.reset_index(drop=True)
    return df


def build_checkpoint(df: pd.DataFrame):
    """
    Build a GX 1.19 Data Source, Expectation Suite,
    Validation Definition, and Checkpoint.
    """

    context = gx.get_context(mode="ephemeral")

    data_source = context.data_sources.add_pandas(
        name="customer_support_datasource"
    )

    data_asset = data_source.add_dataframe_asset(
        name="customer_support_asset"
    )

    batch_definition = data_asset.add_batch_definition_whole_dataframe(
        name="customer_support_batch"
    )

    suite = context.suites.add(
        gx.core.expectation_suite.ExpectationSuite(
            name="customer_support_quality_suite"
        )
    )

    suite.add_expectation(
        gx.expectations.ExpectColumnValuesToNotBeNull(
            column="ticket_id"
        )
    )

    suite.add_expectation(
        gx.expectations.ExpectColumnValuesToBeUnique(
            column="ticket_id"
        )
    )

    suite.add_expectation(
        gx.expectations.ExpectColumnValuesToNotBeNull(
            column="customer_name"
        )
    )

    suite.add_expectation(
        gx.expectations.ExpectColumnValuesToMatchRegex(
            column="ticket_id",
            regex=r"^\d+$",
        )
    )

    suite.add_expectation(
        gx.expectations.ExpectColumnValuesToBeInSet(
            column="priority",
            value_set=VALID_PRIORITIES,
        )
    )

    suite.add_expectation(
        gx.expectations.ExpectColumnValuesToBeInSet(
            column="status",
            value_set=VALID_STATUSES,
        )
    )

    validation_definition = context.validation_definitions.add(
        gx.core.validation_definition.ValidationDefinition(
            name="customer_support_validation_definition",
            data=batch_definition,
            suite=suite,
        )
    )

    checkpoint = context.checkpoints.add(
        gx.Checkpoint(
            name="customer_support_checkpoint",
            validation_definitions=[validation_definition],
            result_format="COMPLETE",
        )
    )

    return checkpoint


def build_invalid_mask(df: pd.DataFrame) -> pd.Series:
    """
    Build a row-level quarantine mask matching the GX rules.

    GX runs the formal quality gate through the Checkpoint.
    This mask is used to physically separate valid and invalid rows.
    """

    ticket_id_text = df["ticket_id"].astype("string").str.strip()

    invalid_mask = (
        df["ticket_id"].isna()
        | ticket_id_text.eq("")
        | ~ticket_id_text.str.fullmatch(r"\d+", na=False)
        | df["ticket_id"].duplicated(keep=False)
        | df["customer_name"].isna()
        | df["customer_name"].astype("string").str.strip().eq("")
        | ~df["priority"].isin(VALID_PRIORITIES)
        | ~df["status"].isin(VALID_STATUSES)
    )

    return invalid_mask


def write_quality_outputs(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Write valid rows and quarantined rows to separate CSV files."""

    invalid_mask = build_invalid_mask(df)

    valid_df = df.loc[~invalid_mask].copy()
    quarantine_df = df.loc[invalid_mask].copy()

    VALIDATION_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    valid_df.to_csv(VALID_OUTPUT_PATH, index=False)
    quarantine_df.to_csv(QUARANTINE_OUTPUT_PATH, index=False)

    return valid_df, quarantine_df


def main() -> None:
    """Run the Great Expectations quality gate and quarantine bad rows."""

    df = load_data()

    checkpoint = build_checkpoint(df)

    print("[VALIDATE] Running Great Expectations Checkpoint...")

    checkpoint_result = checkpoint.run(
        batch_parameters={"dataframe": df}
    )

    print(checkpoint_result.describe())

    valid_df, quarantine_df = write_quality_outputs(df)

    print(f"Valid rows: {len(valid_df)}")
    print(f"Quarantined rows: {len(quarantine_df)}")
    print(f"Valid output: {VALID_OUTPUT_PATH}")
    print(f"Quarantine output: {QUARANTINE_OUTPUT_PATH}")

    if checkpoint_result.success:
        print("[RESULT] Great Expectations quality gate PASSED.")
    else:
        print(
            "[RESULT] Great Expectations quality gate FAILED. "
            "Invalid rows were moved to quarantine."
        )


if __name__ == "__main__":
    main()