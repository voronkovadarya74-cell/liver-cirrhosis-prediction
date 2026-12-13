FROM python:3.12-slim

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY src/ ./src/
COPY models/ ./models/
COPY data/raw/train.csv ./data/raw/train.csv

# Обучаем модель при сборке образа с локального файла, если артефактов ещё нет
RUN mkdir -p models && \
    if [ ! -f models/cirrhosis_catboost_model.cbm ]; then python -m src.train; fi

EXPOSE 8000 8501
