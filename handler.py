import os
from typing import Any, Dict, List, Optional, Tuple, Union

try:
    import runpod
except Exception:
    runpod = None

try:
    import numpy as np
except Exception:
    np = None

try:
    import requests
except Exception:
    requests = None

try:
    import spacy
except Exception:
    spacy = None

try:
    from transformers import pipeline as hf_pipeline
except Exception:
    hf_pipeline = None

try:
    from transformers import AutoTokenizer
except Exception:
    AutoTokenizer = None

try:
    from transformers import AutoModelForTokenClassification
except Exception:
    AutoModelForTokenClassification = None

try:
    from transformers import AutoModelForSequenceClassification
except Exception:
    AutoModelForSequenceClassification = None

try:
    import torch
except Exception:
    torch = None

try:
    import langid
except Exception:
    langid = None




def _to_py_scalar(x: Any) -> Any:
    if np is not None:
        if isinstance(x, (np.integer,)):
            return int(x)
        if isinstance(x, (np.floating,)):
            return float(x)
        if isinstance(x, (np.bool_,)):
            return bool(x)
    return x


def json_safe(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [json_safe(v) for v in obj]
    if np is not None and isinstance(obj, np.ndarray):
        return json_safe(obj.tolist())
    return _to_py_scalar(obj)




_ALLOWED_SPACY_NER_MODELS = {
    "en_core_web_sm",
    "en_core_web_lg",
    "xx_ent_wiki_sm",
    "de_core_news_sm",
    "fr_core_news_sm",
    "es_core_news_sm",
}

_ALLOWED_HF_NER_MODELS = {
    "dslim/bert-base-NER",
    "Davlan/bert-base-multilingual-cased-ner-hrl",
    "HooshvareLab/bert-fa-base-uncased-ner-peyma",
}

_ALLOWED_SENTIMENT_MODELS = {
    "cardiffnlp/twitter-roberta-base-sentiment-latest",
    "nlptown/bert-base-multilingual-uncased-sentiment",
    "HooshvareLab/bert-fa-base-uncased-sentiment-deepsentipers-multi",
}

_VALID_TASKS = {
    "ner",
    "sentiment",
    "pos",
    "lang_detect",
    "tokenize",
    "noun_phrases",
}

_SPACY_ONLY_TASKS = {"pos", "tokenize", "noun_phrases"}

_VALID_HF_AGGREGATIONS = {"simple", "first", "average", "max", "none"}




_SPACY_CACHE: Dict[str, Any] = {}
_NER_PIPELINE_CACHE: Dict[Tuple[str, str, str], Any] = {}
_SENT_PIPELINE_CACHE: Dict[Tuple[str, str], Any] = {}


def _resolve_device(device: Optional[str]) -> str:
    """Return a friendly device string ('cuda' or 'cpu')."""
    if device:
        return device
    if torch is not None and getattr(torch, "cuda", None) is not None:
        try:
            if torch.cuda.is_available():
                return "cuda"
        except Exception:
            pass
    return "cpu"


def _device_index(device: str) -> int:
    """Map a device string to HF pipeline 'device' int (-1 for cpu, 0 for cuda)."""
    return 0 if device == "cuda" else -1


def get_spacy(model_name: str) -> Any:
    """Cache + load a spaCy model. Falls back to xx_ent_wiki_sm if requested
    model is unavailable on disk."""
    if spacy is None:
        raise RuntimeError(
            "spaCy is not installed. Install with `pip install spacy` and "
            "download a model (e.g. `python -m spacy download en_core_web_sm`)."
        )
    if model_name in _SPACY_CACHE:
        return _SPACY_CACHE[model_name]
    try:
        nlp = spacy.load(model_name)
    except Exception as e:
        raise RuntimeError(
            f"failed to load spaCy model '{model_name}': {e}. "
            f"Try `python -m spacy download {model_name}`."
        ) from e
    _SPACY_CACHE[model_name] = nlp
    return nlp


def get_ner_pipeline(
    model_name: str,
    device: str = "cpu",
    aggregation_strategy: str = "simple",
) -> Any:
    """Cache + build an HF token-classification pipeline."""
    if hf_pipeline is None:
        raise RuntimeError(
            "transformers.pipeline is unavailable. Install with `pip install "
            "transformers`."
        )
    agg = aggregation_strategy if aggregation_strategy in _VALID_HF_AGGREGATIONS else "simple"
    key = (model_name, device, agg)
    pipe = _NER_PIPELINE_CACHE.get(key)
    if pipe is None:
        kwargs: Dict[str, Any] = {"model": model_name, "device": _device_index(device)}
        if agg != "none":
            kwargs["aggregation_strategy"] = agg
        if AutoTokenizer is not None and AutoModelForTokenClassification is not None:
            try:
                tok = AutoTokenizer.from_pretrained(model_name)
                mdl = AutoModelForTokenClassification.from_pretrained(model_name)
                kwargs["model"] = mdl
                kwargs["tokenizer"] = tok
            except Exception:
                pass
        pipe = hf_pipeline("ner", **kwargs)
        _NER_PIPELINE_CACHE[key] = pipe
    return pipe


def get_sentiment_pipeline(model_name: str, device: str = "cpu") -> Any:
    """Cache + build an HF sequence-classification (sentiment) pipeline."""
    if hf_pipeline is None:
        raise RuntimeError(
            "transformers.pipeline is unavailable. Install with `pip install "
            "transformers`."
        )
    key = (model_name, device)
    pipe = _SENT_PIPELINE_CACHE.get(key)
    if pipe is None:
        kwargs: Dict[str, Any] = {"model": model_name, "device": _device_index(device)}
        if (
            AutoTokenizer is not None
            and AutoModelForSequenceClassification is not None
        ):
            try:
                tok = AutoTokenizer.from_pretrained(model_name)
                mdl = AutoModelForSequenceClassification.from_pretrained(model_name)
                kwargs["model"] = mdl
                kwargs["tokenizer"] = tok
            except Exception:
                pass
        pipe = hf_pipeline("sentiment-analysis", **kwargs)
        _SENT_PIPELINE_CACHE[key] = pipe
    return pipe




def _texts_from_input(inp: Dict[str, Any]) -> List[str]:
    """Normalize 'text' or 'texts' inputs to a list of strings.

    Always returns a list (single 'text' becomes a 1-element list)."""
    if "texts" in inp and inp["texts"] is not None:
        raw = inp["texts"]
        if isinstance(raw, str):
            return [raw]
        if isinstance(raw, list):
            return [str(t) if t is not None else "" for t in raw]
        return [str(raw)]
    if "text" in inp and inp["text"] is not None:
        t = inp["text"]
        if isinstance(t, list):
            return [str(x) if x is not None else "" for x in t]
        return [str(t)]
    return []


def _normalize_tasks(tasks_in: Any) -> List[str]:
    if tasks_in is None:
        return ["ner"]
    if isinstance(tasks_in, str):
        return [tasks_in]
    if isinstance(tasks_in, list):
        return [str(t) for t in tasks_in if t]
    return ["ner"]




def _resolve_engine(task: str, requested: Optional[str]) -> str:
    """Pick the engine for a task.

    Rules:
      - POS, tokenize, noun_phrases: spaCy only.
      - sentiment, lang_detect: HF / langid only (no spaCy fallback).
      - NER: default HF, but spaCy is also acceptable.
    """
    if task in _SPACY_ONLY_TASKS:
        if requested in (None, "spacy", "auto"):
            return "spacy"
        raise ValueError(
            f"task '{task}' is spaCy-only; requested engine '{requested}' is "
            f"not supported."
        )
    if task == "sentiment":
        if requested in (None, "hf", "auto"):
            return "hf"
        raise ValueError(
            f"task 'sentiment' supports only the 'hf' engine; got '{requested}'."
        )
    if task == "lang_detect":
        if requested in (None, "langid", "auto"):
            return "langid"
        raise ValueError(
            f"task 'lang_detect' supports only the 'langid' engine; got "
            f"'{requested}'."
        )
    if task == "ner":
        if requested in (None, "auto"):
            return "hf"
        if requested in ("spacy", "hf"):
            return requested
        raise ValueError(
            f"task 'ner' supports 'spacy' or 'hf' engines; got '{requested}'."
        )
    raise ValueError(f"unknown task: {task}")




def _spacy_ner(nlp: Any, text: str) -> List[Dict[str, Any]]:
    doc = nlp(text)
    ents: List[Dict[str, Any]] = []
    for ent in getattr(doc, "ents", []) or []:
        ents.append(
            {
                "text": getattr(ent, "text", ""),
                "type": getattr(ent, "label_", ""),
                "start": int(getattr(ent, "start_char", 0) or 0),
                "end": int(getattr(ent, "end_char", 0) or 0),
                "score": None,
            }
        )
    return ents


def _hf_ner(pipe: Any, text: str) -> List[Dict[str, Any]]:
    raw = pipe(text) or []
    ents: List[Dict[str, Any]] = []
    for r in raw:
        if not isinstance(r, dict):
            continue
        ents.append(
            {
                "text": r.get("word") or r.get("text") or "",
                "type": r.get("entity_group") or r.get("entity") or "",
                "start": int(r.get("start", 0) or 0),
                "end": int(r.get("end", 0) or 0),
                "score": float(r.get("score", 0.0) or 0.0),
            }
        )
    return ents


def _hf_sentiment(pipe: Any, text: str) -> Dict[str, Any]:
    raw = pipe(text)
    if isinstance(raw, list):
        if not raw:
            return {"label": "", "score": 0.0}
        r = raw[0]
    elif isinstance(raw, dict):
        r = raw
    else:
        return {"label": "", "score": 0.0}
    if not isinstance(r, dict):
        return {"label": "", "score": 0.0}
    return {
        "label": str(r.get("label", "") or ""),
        "score": float(r.get("score", 0.0) or 0.0),
    }


def _spacy_pos(nlp: Any, text: str) -> List[Dict[str, Any]]:
    doc = nlp(text)
    out: List[Dict[str, Any]] = []
    for tok in doc:
        out.append(
            {
                "token": getattr(tok, "text", ""),
                "pos": getattr(tok, "pos_", ""),
                "lemma": getattr(tok, "lemma_", ""),
                "tag": getattr(tok, "tag_", ""),
                "dep": getattr(tok, "dep_", ""),
            }
        )
    return out


def _spacy_tokenize(nlp: Any, text: str) -> List[str]:
    doc = nlp(text)
    return [getattr(tok, "text", "") for tok in doc]


def _spacy_noun_phrases(nlp: Any, text: str) -> List[str]:
    doc = nlp(text)
    chunks = getattr(doc, "noun_chunks", None)
    if chunks is None:
        return []
    try:
        return [getattr(c, "text", str(c)) for c in chunks]
    except Exception:
        return []


def _lang_detect(text: str) -> Dict[str, Any]:
    if not text or not text.strip():
        return {"lang": None, "confidence": 0.0}
    if langid is None:
        return {
            "lang": None,
            "confidence": 0.0,
            "error": "langid not installed",
        }
    try:
        res = langid.classify(text)
        lang_code = str(res[0]) if len(res) > 0 else None
        score = float(res[1]) if len(res) > 1 else 0.0
        return {"lang": lang_code, "confidence": score}
    except Exception as e:
        return {"lang": None, "confidence": 0.0, "error": str(e)}




def _pick_spacy_model_for_text(
    text: str, requested: Optional[str], lang: Optional[str]
) -> str:
    """If user passed an explicit model, honor it. Otherwise pick the
    multilingual model for non-English-looking input, else en_core_web_sm."""
    if requested:
        return requested
    if lang and lang not in ("en", "auto", None):
        return "xx_ent_wiki_sm"
    if text:
        try:
            text.encode("ascii")
        except UnicodeEncodeError:
            return "xx_ent_wiki_sm"
    return os.getenv("SPACY_MODEL", "en_core_web_sm")


def _pick_ner_model(requested: Optional[str], engine: str) -> str:
    if requested:
        return requested
    if engine == "hf":
        return os.getenv("NER_MODEL", "dslim/bert-base-NER")
    return os.getenv("SPACY_MODEL", "en_core_web_sm")


def _pick_sentiment_model(requested: Optional[str]) -> str:
    if requested:
        return requested
    return os.getenv(
        "SENTIMENT_MODEL",
        "cardiffnlp/twitter-roberta-base-sentiment-latest",
    )




def _process_one_text(
    text: str,
    tasks: List[str],
    engines: Dict[str, Optional[str]],
    spacy_model_req: Optional[str],
    ner_model_req: Optional[str],
    sent_model_req: Optional[str],
    aggregation_strategy: str,
    device: str,
    lang_hint: Optional[str],
) -> Dict[str, Any]:
    out: Dict[str, Any] = {"text": text}
    errors: Dict[str, str] = {}

    detected_lang: Optional[str] = None
    if "lang_detect" in tasks:
        ld = _lang_detect(text)
        out["lang"] = ld
        if isinstance(ld, dict):
            detected_lang = ld.get("lang") if "error" not in ld else None

    chosen_lang = lang_hint if lang_hint not in (None, "auto") else detected_lang

    if "ner" in tasks:
        try:
            engine = _resolve_engine("ner", engines.get("ner"))
            if engine == "hf":
                model = _pick_ner_model(ner_model_req, "hf")
                if model not in _ALLOWED_HF_NER_MODELS:
                    pass
                pipe = get_ner_pipeline(model, device, aggregation_strategy)
                out["ner"] = _hf_ner(pipe, text)
            else:
                model = _pick_ner_model(ner_model_req, "spacy") or _pick_spacy_model_for_text(
                    text, spacy_model_req, chosen_lang
                )
                if model in _ALLOWED_HF_NER_MODELS:
                    model = "xx_ent_wiki_sm"
                nlp = get_spacy(model)
                out["ner"] = _spacy_ner(nlp, text)
        except Exception as e:
            errors["ner"] = str(e)
            out["ner"] = []

    if "sentiment" in tasks:
        try:
            _ = _resolve_engine("sentiment", engines.get("sentiment"))
            model = _pick_sentiment_model(sent_model_req)
            if model not in _ALLOWED_SENTIMENT_MODELS:
                pass
            pipe = get_sentiment_pipeline(model, device)
            out["sentiment"] = _hf_sentiment(pipe, text)
        except Exception as e:
            errors["sentiment"] = str(e)
            out["sentiment"] = {"label": "", "score": 0.0, "error": str(e)}

    needs_spacy = any(t in tasks for t in _SPACY_ONLY_TASKS)
    nlp_cache: Optional[Any] = None
    if needs_spacy:
        try:
            spacy_model = _pick_spacy_model_for_text(
                text, spacy_model_req, chosen_lang
            )
            nlp_cache = get_spacy(spacy_model)
        except Exception as e:
            for t in tasks:
                if t in _SPACY_ONLY_TASKS:
                    errors[t] = str(e)
                    if t == "pos":
                        out["pos"] = []
                    elif t == "tokenize":
                        out["tokens"] = []
                    elif t == "noun_phrases":
                        out["noun_phrases"] = []
            nlp_cache = None

    if nlp_cache is not None:
        if "pos" in tasks:
            try:
                _ = _resolve_engine("pos", engines.get("pos"))
                out["pos"] = _spacy_pos(nlp_cache, text)
            except Exception as e:
                errors["pos"] = str(e)
                out["pos"] = []

        if "tokenize" in tasks:
            try:
                _ = _resolve_engine("tokenize", engines.get("tokenize"))
                out["tokens"] = _spacy_tokenize(nlp_cache, text)
            except Exception as e:
                errors["tokenize"] = str(e)
                out["tokens"] = []

        if "noun_phrases" in tasks:
            try:
                _ = _resolve_engine("noun_phrases", engines.get("noun_phrases"))
                out["noun_phrases"] = _spacy_noun_phrases(nlp_cache, text)
            except Exception as e:
                errors["noun_phrases"] = str(e)
                out["noun_phrases"] = []

    if errors:
        out["errors"] = errors
    return out




def _coerce_engine_map(inp: Dict[str, Any]) -> Dict[str, Optional[str]]:
    """Read 'engine' (global) and 'engines' (per-task) into a single map."""
    engines: Dict[str, Optional[str]] = {}
    global_eng = inp.get("engine")
    per_task = inp.get("engines") or {}
    if not isinstance(per_task, dict):
        per_task = {}
    for t in _VALID_TASKS:
        engines[t] = per_task.get(t) if t in per_task else global_eng
    return engines


def handler(event: Dict[str, Any]) -> Dict[str, Any]:
    inp = event.get("input") or {}

    tasks = _normalize_tasks(inp.get("tasks"))
    bad = [t for t in tasks if t not in _VALID_TASKS]
    if bad:
        return {
            "error": (
                f"Unknown task(s): {bad}. Valid tasks: {sorted(_VALID_TASKS)}"
            )
        }

    texts = _texts_from_input(inp)
    if not texts:
        return {
            "error": (
                "Missing input. Provide 'text' (string) or 'texts' (list of "
                "strings)."
            )
        }

    engines = _coerce_engine_map(inp)
    spacy_model = inp.get("spacy_model")
    ner_model = inp.get("ner_model")
    sentiment_model = inp.get("sentiment_model")
    aggregation_strategy = str(
        inp.get("aggregation_strategy", "simple") or "simple"
    )
    if aggregation_strategy not in _VALID_HF_AGGREGATIONS:
        aggregation_strategy = "simple"
    device = _resolve_device(inp.get("device"))
    lang = inp.get("lang", "auto")
    batch_size = int(inp.get("batch_size", 1) or 1)

    results: List[Dict[str, Any]] = []
    for text in texts:
        try:
            results.append(
                _process_one_text(
                    text=text,
                    tasks=tasks,
                    engines=engines,
                    spacy_model_req=spacy_model,
                    ner_model_req=ner_model,
                    sent_model_req=sentiment_model,
                    aggregation_strategy=aggregation_strategy,
                    device=device,
                    lang_hint=lang,
                )
            )
        except Exception as e:
            results.append({"text": text, "error": str(e)})

    response = {
        "results": results,
        "tasks": tasks,
        "device": device,
        "engines": {t: engines.get(t) for t in tasks},
        "spacy_model": spacy_model,
        "ner_model": ner_model,
        "sentiment_model": sentiment_model,
        "aggregation_strategy": aggregation_strategy,
        "batch_size": batch_size,
        "count": len(results),
    }
    return json_safe(response)


if __name__ == "__main__":
    if runpod is not None:
        runpod.serverless.start({"handler": handler})
