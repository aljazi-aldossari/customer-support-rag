
import sys
from pathlib import Path

import pandas as pd

# Add the project root to Python's import path so this file works
# when executed directly or imported by Airflow.
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config.settings import RAW_DATA_PATH
from src.ingestion.mock_broker import MockBroker


REQUIRED_COLUMNS = {
    "ticket_id",
    "customer_name",
    "issue",
    "priority",
    "status",
}

ALLOWED_PRIORITIES = {"Low", "Medium", "High"}
ALLOWED_STATUSES = {"Open", "In Progress", "Resolved", "Closed"}

ACCEPTED_OUTPUT_PATH = "data/ingestion/accepted_tickets.csv"
REJECTED_OUTPUT_PATH = "data/ingestion/rejected_tickets.csv"


def validate_record(record: dict) -> tuple[bool, str]:
    """
    Validate one ticket at the ingestion boundary.

    Returns:
        (True, "") when the record is valid.
        (False, reason) when the record is malformed.
    """

    missing_columns = REQUIRED_COLUMNS - set(record.keys())
    if missing_columns:
        return False, f"Missing columns: {sorted(missing_columns)}"

    required_values = [
        "ticket_id",
        "customer_name",
        "issue",
        "priority",
        "status",
    ]

    for field in required_values:
        value = record.get(field)

        if pd.isna(value) or str(value).strip() == "":
            return False, f"Missing value in field: {field}"

    try:
        int(record["ticket_id"])
    except (TypeError, ValueError):
        return False, "ticket_id must be numeric"

    priority = str(record["priority"]).strip()
    if priority not in ALLOWED_PRIORITIES:
        return False, f"Invalid priority: {priority}"

    status = str(record["status"]).strip()
    if status not in ALLOWED_STATUSES:
        return False, f"Invalid status: {status}"

    return True, ""


def produce_records(df: pd.DataFrame, broker: MockBroker) -> None:
    """Publish every CSV row to the mock message broker."""

    for record in df.to_dict(orient="records"):
        broker.publish(record)

    print(f"Producer published {len(df)} records")


def consume_records(
    broker: MockBroker,
) -> tuple[list[dict], list[dict]]:
    """
    Consume records from the broker and divide them into accepted
    and rejected collections.
    """

    accepted_records = []
    rejected_records = []

    while broker.size() > 0:
        record = broker.consume()

        if record is None:
            continue

        is_valid, rejection_reason = validate_record(record)

        if is_valid:
            accepted_records.append(record)
        else:
            rejected_record = record.copy()
            rejected_record["rejection_reason"] = rejection_reason
            rejected_records.append(rejected_record)

    return accepted_records, rejected_records


def save_results(
    accepted_records: list[dict],
    rejected_records: list[dict],
) -> None:
    """Save accepted and rejected records into separate CSV files."""

    output_directory = Path("data/ingestion")
    output_directory.mkdir(parents=True, exist_ok=True)

    pd.DataFrame(accepted_records).to_csv(
        ACCEPTED_OUTPUT_PATH,
        index=False,
    )

    pd.DataFrame(rejected_records).to_csv(
        REJECTED_OUTPUT_PATH,
        index=False,
    )


def main() -> None:
    """Run the mock producer/consumer ingestion pipeline."""

    df = pd.read_csv(RAW_DATA_PATH)

    broker = MockBroker()

    produce_records(df, broker)

    accepted_records, rejected_records = consume_records(broker)

    save_results(accepted_records, rejected_records)

    print(f"Accepted records: {len(accepted_records)}")
    print(f"Rejected records: {len(rejected_records)}")
    print(f"Accepted output: {ACCEPTED_OUTPUT_PATH}")
    print(f"Rejected output: {REJECTED_OUTPUT_PATH}")


if __name__ == "__main__":
    main()