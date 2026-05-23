FROM python:3.11-slim-bookworm

WORKDIR /app

RUN apt-get update -y \
    && apt-get install -y --no-install-recommends \
       build-essential curl ca-certificates \
    && rm -rf /var/lib/apt/lists/*

RUN python3 -m pip install --no-cache-dir --upgrade pip

COPY requirements.txt /requirements.txt
RUN python3 -m pip install --no-cache-dir -r /requirements.txt

RUN python3 -m spacy download en_core_web_sm \
    && python3 -m spacy download xx_ent_wiki_sm

COPY . .

ENV PYTHONUNBUFFERED=1 \
    HF_HOME=/root/.cache/huggingface \
    NER_MODEL=dslim/bert-base-NER \
    SENTIMENT_MODEL=cardiffnlp/twitter-roberta-base-sentiment-latest \
    SPACY_MODEL=en_core_web_sm

CMD ["python3", "-u", "handler.py"]
