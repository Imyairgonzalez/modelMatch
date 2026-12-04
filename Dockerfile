FROM jupyter/all-spark-notebook:spark-3.5.0

USER root

# ============================================================
# Python
# pandas: lectura de los CSV y consultas
# sqlalchemy + psycopg2-binary: conexion a PostgreSQL
# neo4j: driver del grafo
# boto3: DynamoDB en Ministack
# ============================================================

RUN pip install --no-cache-dir \
    "numpy<2" \
    pandas \
    sqlalchemy \
    psycopg2-binary \
    neo4j \
    boto3 \
    streamlit	

# ============================================================
# Apache Iceberg
# Spark 3.5 + Scala 2.12
# ============================================================

ENV ICEBERG_VERSION=1.10.0

RUN wget -q \
    "https://repo1.maven.org/maven2/org/apache/iceberg/iceberg-spark-runtime-3.5_2.12/${ICEBERG_VERSION}/iceberg-spark-runtime-3.5_2.12-${ICEBERG_VERSION}.jar" \
    -O /usr/local/spark/jars/iceberg-spark-runtime-3.5_2.12.jar

# ============================================================
# PostgreSQL JDBC
# ============================================================

RUN wget -q \
    "https://jdbc.postgresql.org/download/postgresql-42.7.7.jar" \
    -O /usr/local/spark/jars/postgresql-42.7.7.jar

USER ${NB_UID}
