# Installer les dépendances
pip install -r requirements.txt

# Lancer Streamlit
streamlit run app.py

# Lancer Airflow 
cd airflow
$env:AIRFLOW_HOME = "$PWD"
airflow db init
airflow users create --username admin --password admin --firstname Admin --lastname User --role Admin --email admin@example.com

# Terminal 1
airflow scheduler

# Terminal 2
airflow webserver --port 8080