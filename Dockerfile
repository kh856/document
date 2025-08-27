FROM python:3.12.2

WORKDIR /app

COPY . .

RUN python -m pip install -r requirements.txt

EXPOSE 8000

CMD ["streamlit", "run", "health.py", "--server.port=8501", "--server.address=0.0.0.0"]
