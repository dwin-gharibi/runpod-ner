"""CPU-only test for the NLP handler.

All heavyweight optional dependencies (spacy, transformers, torch, langid)
are mocked via sys.modules injection BEFORE handler is imported, so this
runs anywhere with Python + numpy.
"""
from __future__ import annotations

import os
import sys
import types
from typing import Any, Dict, List




class _FakeToken:
    def __init__(
        self,
        text: str,
        pos: str = "NOUN",
        lemma: str = "",
        tag: str = "",
        dep: str = "ROOT",
    ) -> None:
        self.text = text
        self.pos_ = pos
        self.lemma_ = lemma or text.lower()
        self.tag_ = tag or pos
        self.dep_ = dep


class _FakeSpan:
    def __init__(self, text: str, label: str, start_char: int, end_char: int) -> None:
        self.text = text
        self.label_ = label
        self.start_char = start_char
        self.end_char = end_char


class _FakeNounChunk:
    def __init__(self, text: str) -> None:
        self.text = text


class _FakeDoc:
    """Iterable doc-like object. Iterating yields Token-like objects."""

    def __init__(
        self,
        tokens: List[_FakeToken],
        ents: List[_FakeSpan],
        chunks: List[_FakeNounChunk],
    ) -> None:
        self._tokens = tokens
        self.ents = ents
        self.noun_chunks = chunks

    def __iter__(self):
        return iter(self._tokens)


class _FakeSpacyNLP:
    """Callable: nlp(text) -> _FakeDoc."""

    def __init__(self, model_name: str) -> None:
        self.model_name = model_name
        self.call_count = 0

    def __call__(self, text: str) -> _FakeDoc:
        self.call_count += 1
        words = text.split() if text else []
        tokens = [
            _FakeToken(w, pos="PROPN" if w[:1].isupper() else "NOUN", lemma=w.lower())
            for w in words
        ]
        ents: List[_FakeSpan] = []
        cursor = 0
        for w in words:
            start = text.find(w, cursor)
            end = start + len(w) if start >= 0 else cursor + len(w)
            if w[:1].isupper() and w.isalpha():
                ents.append(_FakeSpan(w, "PER", start, end))
            cursor = end
        chunks = [_FakeNounChunk(w) for w in words if w.isalpha()]
        return _FakeDoc(tokens, ents, chunks)


class _FakeSpacyModule:
    def __init__(self) -> None:
        self.load_calls: List[str] = []
        self._available = {
            "en_core_web_sm",
            "en_core_web_lg",
            "xx_ent_wiki_sm",
            "de_core_news_sm",
            "fr_core_news_sm",
            "es_core_news_sm",
        }

    def load(self, model_name: str) -> _FakeSpacyNLP:
        self.load_calls.append(model_name)
        if model_name not in self._available:
            raise OSError(f"spaCy model '{model_name}' not found")
        return _FakeSpacyNLP(model_name)




class _FakeNERPipeline:
    def __init__(self, model: str, aggregation_strategy: str = "simple") -> None:
        self.model = model
        self.aggregation_strategy = aggregation_strategy
        self.calls: List[str] = []

    def __call__(self, text: str):
        self.calls.append(text)
        out = []
        cursor = 0
        for word in text.split():
            start = text.find(word, cursor)
            end = start + len(word)
            cursor = end
            if word[:1].isupper() and word.isalpha():
                out.append(
                    {
                        "entity_group": "PER",
                        "score": 0.97,
                        "word": word,
                        "start": start,
                        "end": end,
                    }
                )
        return out


class _FakeSentimentPipeline:
    def __init__(self, model: str) -> None:
        self.model = model
        self.calls: List[str] = []

    def __call__(self, text: str):
        self.calls.append(text)
        low = text.lower()
        if any(w in low for w in ("love", "great", "awesome", "wonderful", "happy")):
            return [{"label": "POSITIVE", "score": 0.99}]
        if any(w in low for w in ("hate", "bad", "terrible", "awful", "sad")):
            return [{"label": "NEGATIVE", "score": 0.98}]
        return [{"label": "NEUTRAL", "score": 0.6}]


class _UnavailableSentimentPipeline:
    """Raises on construction to simulate model load failure."""

    def __init__(self, model: str) -> None:
        raise RuntimeError(f"could not load sentiment model {model}")


_FAKE_NER_INSTANCES: List[_FakeNERPipeline] = []
_FAKE_SENT_INSTANCES: List[_FakeSentimentPipeline] = []
_SENTIMENT_AVAILABLE = True


def _fake_hf_pipeline(task: str, **kwargs):
    model = kwargs.get("model")
    if hasattr(model, "name_or_path"):
        model_name = model.name_or_path
    elif isinstance(model, str):
        model_name = model
    else:
        model_name = str(model)
    if task == "ner":
        agg = kwargs.get("aggregation_strategy", "simple")
        inst = _FakeNERPipeline(model_name, agg)
        _FAKE_NER_INSTANCES.append(inst)
        return inst
    if task in ("sentiment-analysis", "text-classification"):
        if not _SENTIMENT_AVAILABLE:
            return _UnavailableSentimentPipeline(model_name)
        inst = _FakeSentimentPipeline(model_name)
        _FAKE_SENT_INSTANCES.append(inst)
        return inst
    raise ValueError(f"unsupported fake pipeline task: {task}")


class _FakeAutoTokenizer:
    @classmethod
    def from_pretrained(cls, name, **_kw):
        obj = types.SimpleNamespace(name_or_path=name)
        return obj


class _FakeAutoModelForTokenClassification:
    @classmethod
    def from_pretrained(cls, name, **_kw):
        obj = types.SimpleNamespace(name_or_path=name)
        return obj


class _FakeAutoModelForSequenceClassification:
    @classmethod
    def from_pretrained(cls, name, **_kw):
        obj = types.SimpleNamespace(name_or_path=name)
        return obj


class _FakeLangidModule:
    def __init__(self) -> None:
        self._map = {
            "en": ("the", "is", "and", "of", "weather", "lovely", "today", "movie", "love"),
            "de": ("der", "die", "das", "wetter", "heute", "schön", "berlin", "ist"),
            "fa": ("تهران", "ایران", "پایتخت", "هوا", "خوب", "این", "بود"),
            "fr": ("le", "la", "est", "président", "république"),
            "es": ("el", "clima", "estupendo", "madrid"),
        }

    def classify(self, text: str):
        if not text:
            return ("en", -10.0)
        toks = text.lower().split()
        best_lang = "en"
        best_score = 0
        for lang, words in self._map.items():
            count = sum(1 for t in toks if any(w in t for w in words))
            if count > best_score:
                best_score = count
                best_lang = lang
        return (best_lang, -10.0 * max(1, best_score))


class _FakeTorchCuda:
    @staticmethod
    def is_available() -> bool:
        return False


class _FakeTorchModule:
    cuda = _FakeTorchCuda()




fake_spacy = _FakeSpacyModule()
sys.modules["spacy"] = fake_spacy

fake_transformers = types.ModuleType("transformers")
fake_transformers.pipeline = _fake_hf_pipeline
fake_transformers.AutoTokenizer = _FakeAutoTokenizer
fake_transformers.AutoModelForTokenClassification = _FakeAutoModelForTokenClassification
fake_transformers.AutoModelForSequenceClassification = _FakeAutoModelForSequenceClassification
sys.modules["transformers"] = fake_transformers

sys.modules["langid"] = _FakeLangidModule()
sys.modules["torch"] = _FakeTorchModule()

sys.modules["runpod"] = types.SimpleNamespace(serverless=None)

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import handler




def _reset_caches() -> None:
    handler._SPACY_CACHE.clear()
    handler._NER_PIPELINE_CACHE.clear()
    handler._SENT_PIPELINE_CACHE.clear()
    _FAKE_NER_INSTANCES.clear()
    _FAKE_SENT_INSTANCES.clear()


def _assert(cond: bool, msg: str) -> None:
    if not cond:
        raise AssertionError(msg)




def test_engine_selector_picks_correctly() -> None:
    _reset_caches()
    assert handler._resolve_engine("pos", None) == "spacy"
    assert handler._resolve_engine("tokenize", None) == "spacy"
    assert handler._resolve_engine("noun_phrases", None) == "spacy"
    assert handler._resolve_engine("ner", None) == "hf"
    assert handler._resolve_engine("ner", "spacy") == "spacy"
    raised = False
    try:
        handler._resolve_engine("pos", "hf")
    except ValueError:
        raised = True
    assert raised, "expected POS to reject 'hf' engine"


def test_multi_task_dispatch_single_request() -> None:
    _reset_caches()
    event = {
        "input": {
            "text": "Apple released a new product in California.",
            "tasks": ["ner", "sentiment", "pos", "tokenize", "noun_phrases", "lang_detect"],
        }
    }
    out = handler.handler(event)
    assert "results" in out, f"missing results: {out}"
    assert len(out["results"]) == 1
    r = out["results"][0]
    assert "ner" in r and isinstance(r["ner"], list)
    assert "sentiment" in r and "label" in r["sentiment"]
    assert "pos" in r and isinstance(r["pos"], list) and r["pos"]
    assert "tokens" in r and isinstance(r["tokens"], list) and r["tokens"]
    assert "noun_phrases" in r and isinstance(r["noun_phrases"], list)
    assert "lang" in r and "lang" in r["lang"]
    assert any(e["text"] == "Apple" for e in r["ner"]), f"expected Apple in ner: {r['ner']}"
    first_pos = r["pos"][0]
    for key in ("token", "pos", "lemma", "tag", "dep"):
        assert key in first_pos, f"missing {key} in {first_pos}"


def test_sentiment_unavailable_graceful() -> None:
    global _SENTIMENT_AVAILABLE
    _reset_caches()
    _SENTIMENT_AVAILABLE = False
    try:
        out = handler.handler(
            {
                "input": {
                    "text": "I love this!",
                    "tasks": ["sentiment"],
                }
            }
        )
        r = out["results"][0]
        assert "sentiment" in r
        assert "error" in r["sentiment"] or ("errors" in r and "sentiment" in r["errors"]), (
            f"expected graceful per-task sentiment error, got: {r}"
        )
    finally:
        _SENTIMENT_AVAILABLE = True


def test_multi_language_lang_detect() -> None:
    _reset_caches()
    out = handler.handler(
        {
            "input": {
                "texts": [
                    "The weather is lovely today",
                    "Das Wetter ist heute schön",
                    "تهران پایتخت ایران است",
                ],
                "tasks": ["lang_detect"],
            }
        }
    )
    langs = [r["lang"]["lang"] for r in out["results"]]
    assert langs[0] == "en", f"expected en, got {langs[0]}"
    assert langs[1] == "de", f"expected de, got {langs[1]}"
    assert langs[2] == "fa", f"expected fa, got {langs[2]}"


def test_input_dispatch_text_vs_texts() -> None:
    _reset_caches()
    single = handler.handler({"input": {"text": "Bob met Alice in Paris.", "tasks": ["ner"]}})
    assert len(single["results"]) == 1
    multi = handler.handler(
        {"input": {"texts": ["Foo went home.", "Bar came back."], "tasks": ["ner"]}}
    )
    assert len(multi["results"]) == 2


def test_batch_returns_aligned_results() -> None:
    _reset_caches()
    texts = [
        "Alice greeted Bob.",
        "Carol called Dan.",
        "Eve waved at Frank.",
    ]
    out = handler.handler({"input": {"texts": texts, "tasks": ["ner", "tokenize"]}})
    results = out["results"]
    assert len(results) == len(texts)
    for src, r in zip(texts, results):
        assert r["text"] == src
        assert isinstance(r["ner"], list)
        assert isinstance(r["tokens"], list) and r["tokens"]


def test_aggregation_strategy_passed_to_hf_pipeline() -> None:
    _reset_caches()
    _ = handler.handler(
        {
            "input": {
                "text": "George Washington crossed.",
                "tasks": ["ner"],
                "engine": "hf",
                "aggregation_strategy": "first",
            }
        }
    )
    assert _FAKE_NER_INSTANCES, "expected at least one HF NER pipeline to be built"
    assert _FAKE_NER_INSTANCES[-1].aggregation_strategy == "first", (
        f"aggregation_strategy not passed through; got "
        f"{_FAKE_NER_INSTANCES[-1].aggregation_strategy}"
    )


def test_spacy_ner_when_engine_is_spacy() -> None:
    _reset_caches()
    out = handler.handler(
        {
            "input": {
                "text": "Marie Curie was born in Warsaw.",
                "tasks": ["ner"],
                "engine": "spacy",
                "spacy_model": "en_core_web_sm",
            }
        }
    )
    r = out["results"][0]
    assert isinstance(r["ner"], list)
    assert any(e.get("score") is None for e in r["ner"])


def test_unknown_task_returns_error() -> None:
    _reset_caches()
    out = handler.handler({"input": {"text": "hi", "tasks": ["does_not_exist"]}})
    assert "error" in out and "Unknown task" in out["error"]


def test_missing_input_returns_error() -> None:
    _reset_caches()
    out = handler.handler({"input": {"tasks": ["ner"]}})
    assert "error" in out and "Missing input" in out["error"]


def test_spacy_model_cached() -> None:
    _reset_caches()
    _ = handler.handler({"input": {"text": "Hello world.", "tasks": ["tokenize"]}})
    n_loads_first = len(fake_spacy.load_calls)
    _ = handler.handler({"input": {"text": "Another sentence.", "tasks": ["tokenize"]}})
    n_loads_second = len(fake_spacy.load_calls)
    assert n_loads_second == n_loads_first, (
        f"expected spaCy load to be cached; loads: {fake_spacy.load_calls}"
    )


def test_engine_rejection_for_invalid_combo() -> None:
    """User says engine='spacy' for sentiment → graceful per-task error."""
    _reset_caches()
    out = handler.handler(
        {
            "input": {
                "text": "I love this.",
                "tasks": ["sentiment"],
                "engines": {"sentiment": "spacy"},
            }
        }
    )
    r = out["results"][0]
    has_error = (
        "error" in r.get("sentiment", {})
        or ("errors" in r and "sentiment" in r["errors"])
    )
    assert has_error, f"expected engine-rejection error for sentiment, got {r}"



TESTS = [
    test_engine_selector_picks_correctly,
    test_multi_task_dispatch_single_request,
    test_sentiment_unavailable_graceful,
    test_multi_language_lang_detect,
    test_input_dispatch_text_vs_texts,
    test_batch_returns_aligned_results,
    test_aggregation_strategy_passed_to_hf_pipeline,
    test_spacy_ner_when_engine_is_spacy,
    test_unknown_task_returns_error,
    test_missing_input_returns_error,
    test_spacy_model_cached,
    test_engine_rejection_for_invalid_combo,
]


if __name__ == "__main__":
    for fn in TESTS:
        name = fn.__name__
        try:
            fn()
            print(f"  ok  - {name}")
        except Exception as exc:
            print(f"  FAIL - {name}: {exc}")
            raise
    print(f"\n{len(TESTS)} passed")
    print("ALL TESTS PASSED")
