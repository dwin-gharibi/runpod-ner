# Runpod NLP — NER · Sentiment · POS · Lang-Detect · Tokenize

A serverless multi-task NLP toolbox for RunPod. One endpoint, many jobs:

- **Named-Entity Recognition (NER)** — persons, organizations, locations, dates, products…
- **Sentiment** — positive / negative / neutral (or 1–5 stars for the multilingual model)
- **Part-of-Speech (POS)** — noun, verb, adjective, lemma, dependency relation
- **Language detection** — ISO 639-1 codes via `langid`
- **Tokenization** — language-aware word tokens
- **Noun-phrase extraction** — base noun chunks

Two engines are exposed so you can trade quality for cost:

| Engine | Use it for | Strengths | Weaknesses |
|---|---|---|---|
| **spaCy** | POS, tokenize, noun-phrases, fast English NER, multilingual NER | CPU-fast, low memory, all tasks in one model | Lower NER quality than transformers; needs per-language model download |
| **HF (transformers)** | High-quality NER, all sentiment | Best-in-class accuracy, language-specific options, GPU-accelerable | Slower cold start, larger memory, only token-classification / sequence-classification tasks |

Defaults: NER → HuggingFace, sentiment → HuggingFace, POS / tokenize / noun_phrases → spaCy, lang_detect → langid.

---

## Languages

| Language | Code | NER (HF) | NER (spaCy) | Sentiment |
|---|---|---|---|---|
| English | en | `dslim/bert-base-NER` | `en_core_web_sm`, `en_core_web_lg` | `cardiffnlp/twitter-roberta-base-sentiment-latest` |
| German | de | `Davlan/bert-base-multilingual-cased-ner-hrl` | `de_core_news_sm` | `nlptown/bert-base-multilingual-uncased-sentiment` |
| French | fr | `Davlan/bert-base-multilingual-cased-ner-hrl` | `fr_core_news_sm` | `nlptown/...` |
| Spanish | es | `Davlan/bert-base-multilingual-cased-ner-hrl` | `es_core_news_sm` | `nlptown/...` |
| Persian / Farsi | fa | `HooshvareLab/bert-fa-base-uncased-ner-peyma` | `xx_ent_wiki_sm` | `HooshvareLab/bert-fa-base-uncased-sentiment-deepsentipers-multi` |
| Arabic | ar | `Davlan/bert-base-multilingual-cased-ner-hrl` | `xx_ent_wiki_sm` | `nlptown/...` |
| Other (10+) | — | `Davlan/bert-base-multilingual-cased-ner-hrl` | `xx_ent_wiki_sm` | `nlptown/...` |

For Persian, the HooshvareLab models are the strongest specialized open-source choice.

---

## Input schema

```jsonc
{
  "input": {
    // EITHER 'text' (string) OR 'texts' (list of strings)
    "text": "Barack Obama was born in Hawaii.",
    "texts": ["...", "..."],

    "tasks": ["ner", "sentiment", "pos", "lang_detect", "tokenize", "noun_phrases"],

    // Optional: choose engine globally OR per task
    "engine": "hf",                          // "spacy" | "hf" | "langid" | "auto"
    "engines": {"ner": "hf", "pos": "spacy"},

    // Model overrides (otherwise picked from env defaults)
    "ner_model":        "dslim/bert-base-NER",
    "sentiment_model":  "cardiffnlp/twitter-roberta-base-sentiment-latest",
    "spacy_model":      "en_core_web_sm",

    // HF NER specific
    "aggregation_strategy": "simple",        // simple | first | average | max | none

    // Language hint (controls spaCy model auto-pick)
    "lang": "auto",                          // "auto" | "en" | "fa" | …

    "batch_size": 1,
    "device":     "cpu"                      // "cpu" | "cuda"
  }
}
```

## Output schema

```jsonc
{
  "results": [
    {
      "text": "Barack Obama was born in Hawaii.",
      "ner":          [{"text": "Barack Obama", "type": "PER", "start": 0, "end": 12, "score": 0.998}],
      "sentiment":    {"label": "neutral", "score": 0.71},
      "pos":          [{"token": "Barack", "pos": "PROPN", "lemma": "Barack", "tag": "NNP", "dep": "compound"}],
      "lang":         {"lang": "en", "confidence": -45.3},
      "tokens":       ["Barack", "Obama", "was", "born", "in", "Hawaii", "."],
      "noun_phrases": ["Barack Obama", "Hawaii"]
    }
  ],
  "tasks": ["ner", "sentiment", ...],
  "device": "cpu",
  "engines": {"ner": "hf", ...},
  "ner_model": "dslim/bert-base-NER",
  "sentiment_model": "cardiffnlp/twitter-roberta-base-sentiment-latest",
  "spacy_model": "en_core_web_sm",
  "aggregation_strategy": "simple",
  "batch_size": 1,
  "count": 1
}
```

Notes:
- One result entry per input text. A single `"text"` becomes a 1-element `results` array.
- spaCy NER doesn't expose per-entity scores by default → `"score": null`.
- `langid` returns a log-probability (not 0–1), surfaced verbatim as `confidence`.
- Per-task failures are captured per result under `errors`, so one bad task doesn't fail the request.

---

## Example payloads

### 1. NER (English, HF — best quality)

```json
{
  "input": {
    "text": "Steve Jobs founded Apple in Cupertino in 1976.",
    "tasks": ["ner"],
    "ner_model": "dslim/bert-base-NER"
  }
}
```

### 2. NER (Persian, HooshvareLab)

```json
{
  "input": {
    "text": "بارک اوباما رئیس جمهور آمریکا بود.",
    "tasks": ["ner"],
    "ner_model": "HooshvareLab/bert-fa-base-uncased-ner-peyma",
    "engine": "hf"
  }
}
```

### 3. Sentiment (English)

```json
{
  "input": {
    "text": "This movie was utterly disappointing.",
    "tasks": ["sentiment"]
  }
}
```

### 4. POS + tokenize (spaCy)

```json
{
  "input": {
    "text": "The quick brown fox jumps over the lazy dog.",
    "tasks": ["pos", "tokenize"],
    "spacy_model": "en_core_web_sm"
  }
}
```

### 5. Full pipeline (everything at once)

```json
{
  "input": {
    "text": "Tesla announced strong sales in Berlin, and Elon Musk seemed delighted.",
    "tasks": ["ner", "sentiment", "pos", "lang_detect", "tokenize", "noun_phrases"]
  }
}
```

### 6. Batch (list of texts)

```json
{
  "input": {
    "texts": [
      "Microsoft acquired GitHub.",
      "Marie Curie was born in Warsaw.",
      "The Eiffel Tower is in Paris."
    ],
    "tasks": ["ner"]
  }
}
```

### 7. Multilingual batch with lang detection

```json
{
  "input": {
    "texts": [
      "The weather in Paris is lovely today.",
      "Das Wetter ist heute schön in Berlin.",
      "هوای تهران امروز بسیار خوب است."
    ],
    "tasks": ["lang_detect", "ner"],
    "ner_model": "Davlan/bert-base-multilingual-cased-ner-hrl"
  }
}
```

### 8. HF NER with explicit aggregation strategy

```json
{
  "input": {
    "text": "George Washington crossed the Delaware.",
    "tasks": ["ner"],
    "engine": "hf",
    "aggregation_strategy": "first"
  }
}
```

---

## Deployment

```bash
# Build the image
docker build -t runpod-ner .

# Test locally (one-shot invocation)
docker run --rm -i runpod-ner python3 -c "
from handler import handler
import json
print(json.dumps(handler({'input': {'text': 'Hello from London.'}}), indent=2))
"

# Push to RunPod (via the RunPod Hub or your registry of choice)
```

When deploying to RunPod, pick the `Runpod NLP` template, set the env vars, and deploy as a serverless worker. The default container image is CPU-only — for GPU, swap the Dockerfile base to `nvidia/cuda:12.1.0-runtime-ubuntu22.04` and install `torch` from the CUDA wheels index.

---

## Performance notes

- **CPU** is fine for spaCy small models and `dslim/bert-base-NER` (~110 MB). Expect 50–200 ms per short text after warmup.
- **GPU** mainly helps for batch sizes > 8 and for the multilingual / Persian transformer models.
- First request loads the model into the cache. Subsequent requests reuse it; keep the worker warm to avoid cold-start latency.
- HF NER aggregation: `simple` merges consecutive subword tokens of the same entity (recommended); `first` uses the label of the first subword (closer to raw model output); `none` returns one entry per subword.

## spaCy model downloads

The Docker image pre-installs `en_core_web_sm` and `xx_ent_wiki_sm`. Larger / language-specific models (`en_core_web_lg`, `de_core_news_sm`, `fr_core_news_sm`, `es_core_news_sm`) are **not** pre-pulled to keep the image small; download them at build time if you need them:

```dockerfile
RUN python3 -m spacy download de_core_news_sm \
    && python3 -m spacy download fr_core_news_sm \
    && python3 -m spacy download es_core_news_sm \
    && python3 -m spacy download en_core_web_lg
```

If a request specifies a spaCy model that isn't installed in the container, the request will return a graceful error pointing to the right `spacy download` command.
