FROM tensorflow/tensorflow:2.12.0

WORKDIR /app

COPY . /app

CMD ["python", "predict.py"]
