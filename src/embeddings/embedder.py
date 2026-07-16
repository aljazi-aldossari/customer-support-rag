import os  # Used to ensure the output directory exists
import numpy as np  # Used to save the embeddings as a .npy file
import pandas as pd  # Used to read the cleaned dataset
from sentence_transformers import SentenceTransformer  # Used to generate text embeddings


def main():
    # ---------------------------------------------------------
    # Load the cleaned customer support tickets dataset
    # ---------------------------------------------------------
    input_path = "data/processed/customer_support_tickets_clean.csv"
    df = pd.read_csv(input_path)

    # ---------------------------------------------------------
    # Extract the "issue" column as a list of text strings
    # ---------------------------------------------------------
    issues = df["issue"].astype(str).tolist()

    # ---------------------------------------------------------
    # Load the pre-trained sentence embedding model
    # ---------------------------------------------------------
    model = SentenceTransformer("all-MiniLM-L6-v2")

    # ---------------------------------------------------------
    # Generate embeddings for each issue description
    # ---------------------------------------------------------
    embeddings = model.encode(issues, show_progress_bar=True)

    # ---------------------------------------------------------
    # Ensure the output directory exists before saving
    # ---------------------------------------------------------
    output_path = "data/embeddings/issue_embeddings.npy"
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    # ---------------------------------------------------------
    # Save the embeddings array to disk in .npy format
    # ---------------------------------------------------------
    np.save(output_path, embeddings)

    # ---------------------------------------------------------
    # Print summary information about the embedding process
    # ---------------------------------------------------------
    num_records = embeddings.shape[0]
    embedding_dimension = embeddings.shape[1]
    print(f"Number of records embedded: {num_records}")
    print(f"Embedding dimension: {embedding_dimension}")
    print(f"Output file path: {output_path}")


# ---------------------------------------------------------
# Entry point: run main() only when this script is executed directly
# ---------------------------------------------------------
if __name__ == "__main__":
    main()