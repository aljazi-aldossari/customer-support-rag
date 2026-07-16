import pandas as pd  # Used to read the cleaned dataset
import numpy as np  # Used to load the saved embeddings array
from qdrant_client import QdrantClient  # Qdrant client for vector storage
from qdrant_client.models import Distance, VectorParams, PointStruct  # Qdrant data models


def main():
    # ---------------------------------------------------------
    # Load the cleaned customer support tickets dataset
    # ---------------------------------------------------------
    data_path = "data/processed/customer_support_tickets_clean.csv"
    df = pd.read_csv(data_path)

    # ---------------------------------------------------------
    # Load the previously generated issue embeddings
    # ---------------------------------------------------------
    embeddings_path = "data/embeddings/issue_embeddings.npy"
    embeddings = np.load(embeddings_path)

    # ---------------------------------------------------------
    # Determine the vector dimension from the embeddings array
    # ---------------------------------------------------------
    vector_dimension = embeddings.shape[1]

    # ---------------------------------------------------------
    # Create an in-memory Qdrant client (no external server needed)
    # ---------------------------------------------------------
    client = QdrantClient(":memory:")

    # ---------------------------------------------------------
    # Create a collection configured for cosine distance
    # ---------------------------------------------------------
    collection_name = "customer_support_tickets"
    client.create_collection(
        collection_name=collection_name,
        vectors_config=VectorParams(size=vector_dimension, distance=Distance.COSINE),
    )

    # ---------------------------------------------------------
    # Build a list of points, each containing:
    # - a unique id
    # - the embedding vector
    # - a payload with the ticket's metadata fields
    # ---------------------------------------------------------
    points = []
    for i, row in df.iterrows():
        point = PointStruct(
            id=i,
            vector=embeddings[i].tolist(),
            payload={
                "ticket_id": row["ticket_id"],
                "customer_name": row["customer_name"],
                "issue": row["issue"],
                "priority": row["priority"],
                "status": row["status"],
            },
        )
        points.append(point)

    # ---------------------------------------------------------
    # Upload (upsert) all points into the Qdrant collection
    # ---------------------------------------------------------
    client.upsert(collection_name=collection_name, points=points)

    # ---------------------------------------------------------
    # Retrieve collection info to confirm the number of stored vectors
    # ---------------------------------------------------------
    collection_info = client.get_collection(collection_name=collection_name)
    num_stored_vectors = collection_info.points_count

    # ---------------------------------------------------------
    # Print summary information about the vector store
    # ---------------------------------------------------------
    print(f"Collection name: {collection_name}")
    print(f"Number of stored vectors: {num_stored_vectors}")
    print(f"Vector dimension: {vector_dimension}")


# ---------------------------------------------------------
# Entry point: run main() only when this script is executed directly
# ---------------------------------------------------------
if __name__ == "__main__":
    main()