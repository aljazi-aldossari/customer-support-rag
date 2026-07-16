import pandas as pd  # Pandas is used for reading and validating the CSV data


def main():
    # ---------------------------------------------------------
    # Read the raw customer support tickets CSV file into a DataFrame
    # ---------------------------------------------------------
    file_path = "data/raw/customer_support_tickets.csv"
    df = pd.read_csv(file_path)

    # ---------------------------------------------------------
    # Check 1: Number of missing values in each column
    # ---------------------------------------------------------
    print("Check 1: Missing values per column")
    missing_counts = df.isnull().sum()
    print(missing_counts)
    # This check is informational, so it always passes as long as it runs
    print("PASS: Missing value counts calculated\n")

    # ---------------------------------------------------------
    # Check 2: Number of duplicated rows
    # ---------------------------------------------------------
    print("Check 2: Duplicated rows")
    duplicate_count = df.duplicated().sum()
    print(f"Number of duplicated rows: {duplicate_count}")
    if duplicate_count == 0:
        print("PASS: No duplicated rows found\n")
    else:
        print("FAIL: Duplicated rows found\n")

    # ---------------------------------------------------------
    # Check 3: Whether ticket_id values are unique
    # ---------------------------------------------------------
    print("Check 3: ticket_id uniqueness")
    is_ticket_id_unique = df["ticket_id"].is_unique
    print(f"ticket_id is unique: {is_ticket_id_unique}")
    if is_ticket_id_unique:
        print("PASS: All ticket_id values are unique\n")
    else:
        print("FAIL: Duplicate ticket_id values found\n")

    # ---------------------------------------------------------
    # Check 4: Whether priority contains only allowed values
    # ---------------------------------------------------------
    print("Check 4: priority allowed values")
    allowed_priorities = {"Low", "Medium", "High"}
    actual_priorities = set(df["priority"].dropna().unique())
    invalid_priorities = actual_priorities - allowed_priorities
    print(f"Allowed values: {allowed_priorities}")
    print(f"Found values: {actual_priorities}")
    if len(invalid_priorities) == 0:
        print("PASS: priority column contains only allowed values\n")
    else:
        print(f"FAIL: Unexpected priority values found: {invalid_priorities}\n")

    # ---------------------------------------------------------
    # Check 5: Whether status contains only allowed values
    # ---------------------------------------------------------
    print("Check 5: status allowed values")
    allowed_statuses = {"Open", "In Progress", "Resolved", "Closed"}
    actual_statuses = set(df["status"].dropna().unique())
    invalid_statuses = actual_statuses - allowed_statuses
    print(f"Allowed values: {allowed_statuses}")
    print(f"Found values: {actual_statuses}")
    if len(invalid_statuses) == 0:
        print("PASS: status column contains only allowed values\n")
    else:
        print(f"FAIL: Unexpected status values found: {invalid_statuses}\n")


# ---------------------------------------------------------
# Entry point: run main() only when this script is executed directly
# ---------------------------------------------------------
if __name__ == "__main__":
    main()