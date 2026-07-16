import pandas as pd  # Pandas is used for reading, cleaning, and saving the data


def main():
    # ---------------------------------------------------------
    # Read the raw customer support tickets CSV file into a DataFrame
    # ---------------------------------------------------------
    input_path = "data/raw/customer_support_tickets.csv"
    df = pd.read_csv(input_path)

    # ---------------------------------------------------------
    # Identify all columns with string (object) data type
    # ---------------------------------------------------------
    string_columns = df.select_dtypes(include="object").columns

    # ---------------------------------------------------------
    # Remove leading and trailing spaces from all string columns
    # ---------------------------------------------------------
    for column in string_columns:
        df[column] = df[column].str.strip()

    # ---------------------------------------------------------
    # Standardize customer_name using title case
    # (e.g. "john doe" -> "John Doe")
    # ---------------------------------------------------------
    df["customer_name"] = df["customer_name"].str.title()

    # ---------------------------------------------------------
    # Ensure the output directory exists before saving
    # ---------------------------------------------------------
    import os
    output_path = "data/processed/customer_support_tickets_clean.csv"
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    # ---------------------------------------------------------
    # Save the cleaned dataset to the processed data folder
    # ---------------------------------------------------------
    df.to_csv(output_path, index=False)

    # ---------------------------------------------------------
    # Print summary information about the cleaned dataset
    # ---------------------------------------------------------
    num_rows = df.shape[0]
    num_columns = df.shape[1]
    print(f"Number of rows: {num_rows}")
    print(f"Number of columns: {num_columns}")
    print(f"Output file path: {output_path}")


# ---------------------------------------------------------
# Entry point: run main() only when this script is executed directly
# ---------------------------------------------------------
if __name__ == "__main__":
    main()