from datetime import datetime

from airflow import DAG
from airflow.operators.python import PythonOperator

from src.ingestion.stream_ingestor import main as ingest_data
from src.validation.data_validator import main as validate_data
from src.processing.cleaner import main as clean_data
from src.embeddings.embedder import main as generate_embeddings
from src.vectorstore.qdrant_store import main as index_vectors


default_args = {
    "owner": "Aljazi",
    "start_date": datetime(2026, 1, 1),
    "retries": 1,
}


with DAG(
    dag_id="customer_support_pipeline",
    default_args=default_args,
    schedule=None,
    catchup=False,
    description="Customer Support Data Engineering Pipeline",
) as dag:

    ingestion_task = PythonOperator(
        task_id="ingestion",
        python_callable=ingest_data,
    )

    validation_task = PythonOperator(
        task_id="validation",
        python_callable=validate_data,
    )

    cleaning_task = PythonOperator(
        task_id="cleaning",
        python_callable=clean_data,
    )

    embedding_task = PythonOperator(
        task_id="embedding",
        python_callable=generate_embeddings,
    )

    indexing_task = PythonOperator(
        task_id="indexing",
        python_callable=index_vectors,
    )

    ingestion_task >> validation_task >> cleaning_task >> embedding_task >> indexing_task