
import pandas as pd  # Pandas is used for reading and inspecting the CSV data


def main():
    # ---------------------------------------------------------
    # Read the raw customer support tickets CSV file into a DataFrame
    # ---------------------------------------------------------
    file_path = "data/raw/customer_support_tickets.csv"
    df = pd.read_csv(file_path)

    # ---------------------------------------------------------
    # Determine the number of rows in the dataset
    # ---------------------------------------------------------
    num_rows = df.shape[0]

    # ---------------------------------------------------------
    # Determine the number of columns in the dataset
    # ---------------------------------------------------------
    num_columns = df.shape[1]

    # ---------------------------------------------------------
    # Get the list of column names
    # ---------------------------------------------------------
    column_names = list(df.columns)

    # ---------------------------------------------------------
    # Print the collected information to the console
    # ---------------------------------------------------------
    print(f"Number of rows: {num_rows}")
    print(f"Number of columns: {num_columns}")
    print(f"Column names: {column_names}")


# ---------------------------------------------------------
# Entry point: run main() only when this script is executed directly
# ---------------------------------------------------------
if __name__ == "__main__":
    main()