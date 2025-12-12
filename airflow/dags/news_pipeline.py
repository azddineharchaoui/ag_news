from airflow import DAG
from airflow.operators.python import PythonOperator
from datetime import datetime, timedelta
import pandas as pd
import numpy as np
import re
from datasets import load_dataset
from sentence_transformers import SentenceTransformer
import chromadb
from chromadb.config import Settings
import nltk
from transformers import AutoTokenizer, AutoModelForSequenceClassification, TrainingArguments, Trainer
import torch
from sklearn.metrics import accuracy_score

def download_nltk_data():
    nltk.download('stopwords')

def load_data():
    ds = load_dataset("SetFit/ag_news")
    df_train = pd.DataFrame(ds['train'])
    df_test = pd.DataFrame(ds['test'])
    
    df_train.to_csv('/tmp/train_data.csv', index=False)
    df_test.to_csv('/tmp/test_data.csv', index=False)
    print(f"Train: {len(df_train)}, Test: {len(df_test)}")

def preprocess_data():
    from nltk.corpus import stopwords
    stop_words = set(stopwords.words('english'))
    
    df_train = pd.read_csv('/tmp/train_data.csv')
    df_test = pd.read_csv('/tmp/test_data.csv')
    
    def preprocess_text(text):
        text = text.lower()
        text = re.sub(r'[^\w\s]', '', text)
        text = ' '.join([word for word in text.split() if word not in stop_words])
        return text
    
    df_train['processed_text'] = df_train['text'].apply(preprocess_text)
    df_test['processed_text'] = df_test['text'].apply(preprocess_text)
    
    df_train.to_csv('/tmp/train_processed.csv', index=False)
    df_test.to_csv('/tmp/test_processed.csv', index=False)
    print("Preprocessing completed")

def generate_embeddings():
    df_train = pd.read_csv('/tmp/train_processed.csv')
    df_test = pd.read_csv('/tmp/test_processed.csv')
    
    embedding_model = SentenceTransformer('paraphrase-multilingual-MiniLM-L12-v2')
    
    train_embeddings = embedding_model.encode(df_train['processed_text'].tolist(), batch_size=32)
    test_embeddings = embedding_model.encode(df_test['processed_text'].tolist(), batch_size=32)
    
    np.save('/tmp/train_embeddings.npy', train_embeddings)
    np.save('/tmp/test_embeddings.npy', test_embeddings)
    print(f"Embeddings: train={train_embeddings.shape}, test={test_embeddings.shape}")

def store_in_chromadb():
    df_train = pd.read_csv('/tmp/train_processed.csv')
    df_test = pd.read_csv('/tmp/test_processed.csv')
    train_embeddings = np.load('/tmp/train_embeddings.npy')
    test_embeddings = np.load('/tmp/test_embeddings.npy')
    
    chroma_client = chromadb.Client(Settings(persist_directory="/tmp/chroma_db"))
    
    try:
        chroma_client.delete_collection("train_data")
    except:
        pass
    try:
        chroma_client.delete_collection("test_data")
    except:
        pass
    
    train_collection = chroma_client.create_collection(name="train_data")
    test_collection = chroma_client.create_collection(name="test_data")
    
    batch_size = 1000
    for i in range(0, len(df_train), batch_size):
        end = min(i + batch_size, len(df_train))
        train_collection.add(
            embeddings=train_embeddings[i:end].tolist(),
            metadatas=[{"label": int(label)} for label in df_train['label'].iloc[i:end]],
            ids=[f"train_{j}" for j in range(i, end)]
        )
    
    for i in range(0, len(df_test), batch_size):
        end = min(i + batch_size, len(df_test))
        test_collection.add(
            embeddings=test_embeddings[i:end].tolist(),
            metadatas=[{"label": int(label)} for label in df_test['label'].iloc[i:end]],
            ids=[f"test_{j}" for j in range(i, end)]
        )
    
    print(f"Stored in ChromaDB: train={train_collection.count()}, test={test_collection.count()}")

def train_model():
    from datasets import Dataset
    
    df_train = pd.read_csv('/tmp/train_processed.csv')
    
    train_data = Dataset.from_pandas(df_train[['text', 'label']])
    train_data = train_data.train_test_split(test_size=0.1)
    
    tokenizer = AutoTokenizer.from_pretrained('bert-base-uncased')
    
    def tokenize_function(examples):
        return tokenizer(examples['text'], padding='max_length', truncation=True, max_length=128)
    
    tokenized_datasets = train_data.map(tokenize_function, batched=True)
    
    model = AutoModelForSequenceClassification.from_pretrained('bert-base-uncased', num_labels=4)
    
    training_args = TrainingArguments(
        output_dir="/tmp/model_output",
        num_train_epochs=3,
        per_device_train_batch_size=16,
        per_device_eval_batch_size=16,
        learning_rate=2e-5,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        logging_steps=100
    )
    
    def compute_metrics(eval_pred):
        predictions, labels = eval_pred
        predictions = np.argmax(predictions, axis=1)
        return {"accuracy": accuracy_score(labels, predictions)}
    
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_datasets['train'],
        eval_dataset=tokenized_datasets['test'],
        tokenizer=tokenizer,
        compute_metrics=compute_metrics
    )
    
    trainer.train()
    trainer.save_model("/tmp/final_model")
    tokenizer.save_pretrained("/tmp/final_model")
    print("Model training completed")

def evaluate_model():
    df_test = pd.read_csv('/tmp/test_processed.csv')
    
    tokenizer = AutoTokenizer.from_pretrained("/tmp/final_model")
    model = AutoModelForSequenceClassification.from_pretrained("/tmp/final_model")
    
    from datasets import Dataset
    test_data = Dataset.from_pandas(df_test[['text', 'label']])
    
    def tokenize_function(examples):
        return tokenizer(examples['text'], padding='max_length', truncation=True, max_length=128)
    
    tokenized_test = test_data.map(tokenize_function, batched=True)
    
    training_args = TrainingArguments(
        output_dir="/tmp/eval_output",
        per_device_eval_batch_size=16
    )
    
    def compute_metrics(eval_pred):
        predictions, labels = eval_pred
        predictions = np.argmax(predictions, axis=1)
        return {"accuracy": accuracy_score(labels, predictions)}
    
    trainer = Trainer(
        model=model,
        args=training_args,
        tokenizer=tokenizer,
        compute_metrics=compute_metrics
    )
    
    results = trainer.evaluate(tokenized_test)
    print(f"Evaluation results: {results}")

default_args = {
    'owner': 'airflow',
    'depends_on_past': False,
    'start_date': datetime(2025, 1, 1),
    'email_on_failure': False,
    'email_on_retry': False,
    'retries': 1,
    'retry_delay': timedelta(minutes=5),
}

dag = DAG(
    'news_classification_pipeline',
    default_args=default_args,
    description='Pipeline NLP pour classification de news',
    schedule_interval=None,
    catchup=False,
)

task_nltk = PythonOperator(
    task_id='download_nltk_data',
    python_callable=download_nltk_data,
    dag=dag,
)

task_load = PythonOperator(
    task_id='load_data',
    python_callable=load_data,
    dag=dag,
)

task_preprocess = PythonOperator(
    task_id='preprocess_data',
    python_callable=preprocess_data,
    dag=dag,
)

task_embeddings = PythonOperator(
    task_id='generate_embeddings',
    python_callable=generate_embeddings,
    dag=dag,
)

task_chromadb = PythonOperator(
    task_id='store_in_chromadb',
    python_callable=store_in_chromadb,
    dag=dag,
)

task_train = PythonOperator(
    task_id='train_model',
    python_callable=train_model,
    dag=dag,
)

task_evaluate = PythonOperator(
    task_id='evaluate_model',
    python_callable=evaluate_model,
    dag=dag,
)

task_nltk >> task_load >> task_preprocess >> task_embeddings >> task_chromadb >> task_train >> task_evaluate
