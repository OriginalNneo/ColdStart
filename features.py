"""Shared feature-building helpers for the 03i-03n classical-ML survey lineage.

Deliberate, scoped exception to this project's usual "no cross-notebook imports
beyond utils.py" convention (see notes.md / the round-8 plan) -- explicitly requested
so 03i-03n don't each duplicate up to five feature builders. 03a-03h remain
self-contained and do not import from here.

Every builder follows the project's standing rule: fit on the training split only,
then transform anything else -- never fit on validation/test data.
"""

import re
from collections import Counter

import numpy as np
import textstat
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from wordfreq import zipf_frequency

_word_re = re.compile(r"[A-Za-z']+")
_sent_re = re.compile(r"[.!?]+")


# --- (a) word frequency (wordfreq / Zipf) -----------------------------------------
# Same 7-stat design as 03g_wordfreq_features.ipynb: external, non-train-fit lookup,
# so building the cache from any set of texts (including validation/test) carries no
# label-leakage risk -- it never sees y at all.

NWF = 7


def wordfreq_features(text, zipf_cache):
    words = _word_re.findall(str(text).lower())
    n = len(words)
    if n == 0:
        return np.zeros(NWF)
    zipfs = np.array([zipf_cache.get(w, 0.0) for w in words])
    return np.array([
        zipfs.mean(), np.median(zipfs), zipfs.std(), zipfs.min(),
        (zipfs < 3.0).mean(),   # rarer than 1-per-million
        (zipfs > 6.0).mean(),   # very common (function-word-like)
        (zipfs == 0.0).mean(),  # completely unrecognized
    ])


def build_wordfreq_cache(*text_arrays):
    vocab = set()
    for arr in text_arrays:
        for t in arr:
            vocab.update(_word_re.findall(str(t).lower()))
    return {w: zipf_frequency(w, "en") for w in vocab}


def build_wordfreq(texts, zipf_cache):
    return np.vstack([wordfreq_features(t, zipf_cache) for t in texts]).astype(np.float64)


# --- (b) word 1-2gram + char_wb 3-5gram TF-IDF, sublinear TF ----------------------
# Deliberately different n-gram ranges from 03c's full_stack (word 1-3 / char_wb
# 2-6) -- this is a fresh representation for this new lineage, not the old recipe.

def build_tfidf_stack(texts_tr, texts_other, min_df=2):
    wv = TfidfVectorizer(analyzer="word", ngram_range=(1, 2), min_df=min_df, sublinear_tf=True)
    cv = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=min_df, sublinear_tf=True)
    Xw_tr = wv.fit_transform(texts_tr).astype(np.float32)
    Xc_tr = cv.fit_transform(texts_tr).astype(np.float32)
    Xtr = sparse.hstack([Xw_tr, Xc_tr]).tocsr()
    outs = []
    for T in texts_other:
        Xw = wv.transform(T).astype(np.float32)
        Xc = cv.transform(T).astype(np.float32)
        outs.append(sparse.hstack([Xw, Xc]).tocsr())
    return Xtr, outs, wv, cv


# --- (c) stylometric + readability features ---------------------------------------
# First actual use of textstat in this project -- 03_leaderboard_model used
# hand-rolled regex formulas specifically to avoid the dependency; it's already
# approved and unused, and this round's request names it directly.

NSTYLO = 11
STYLO_READABILITY_NAMES = [
    "text_length", "sentence_length_mean", "sentence_length_variance",
    "type_token_ratio", "comma_rate", "period_rate", "semicolon_rate",
    "question_rate", "exclaim_rate", "flesch_kincaid_grade", "gunning_fog",
]


def stylo_readability_features(text):
    text = str(text)
    n_chars = len(text)
    words = _word_re.findall(text)
    n_words = len(words)
    if n_words == 0 or n_chars == 0:
        return np.zeros(NSTYLO)

    low = [w.lower() for w in words]
    ttr = len(set(low)) / n_words

    sents = [s for s in _sent_re.split(text) if s.strip()]
    slens = (np.fromiter((len(_word_re.findall(s)) for s in sents), dtype=float, count=len(sents))
             if sents else np.array([n_words], dtype=float))

    comma = text.count(",") / n_words
    period = text.count(".") / n_words
    semi = text.count(";") / n_words
    question = text.count("?") / n_words
    exclaim = text.count("!") / n_words

    try:
        fkg = textstat.flesch_kincaid_grade(text)
        fog = textstat.gunning_fog(text)
    except Exception:
        fkg, fog = 0.0, 0.0

    return np.array([
        float(n_chars), slens.mean(), slens.var(), ttr, comma, period, semi,
        question, exclaim, fkg, fog,
    ])


def build_stylo_readability(texts):
    return np.vstack([stylo_readability_features(t) for t in texts]).astype(np.float64)


# --- (d) POS-tag n-grams -----------------------------------------------------------
# New one-time resource fetch: nltk.pos_tag needs
# nltk.download('averaged_perceptron_tagger_eng') on this NLTK version (3.9.2) --
# fetched once during round-8 setup (see notes.md), not done silently at import time
# so a fresh environment gets a clear, deliberate step rather than a hidden download.

def _pos_tag_string(text):
    import nltk
    words = _word_re.findall(str(text))
    if not words:
        return ""
    tags = nltk.pos_tag(words)
    return " ".join(t for _, t in tags)


def build_pos_ngrams(texts_tr, texts_other, ngram_range=(1, 3), min_df=2):
    tag_strings_tr = [_pos_tag_string(t) for t in texts_tr]
    tv = TfidfVectorizer(analyzer="word", token_pattern=r"[^\s]+",
                          ngram_range=ngram_range, min_df=min_df, sublinear_tf=True)
    Xtr = tv.fit_transform(tag_strings_tr).astype(np.float32)
    outs = []
    for T in texts_other:
        tag_strings = [_pos_tag_string(t) for t in T]
        outs.append(tv.transform(tag_strings).astype(np.float32))
    return Xtr, outs, tv


# --- (e) Kneser-Ney trigram LM perplexity ------------------------------------------
# Two class-conditional order-3 KneserNeyInterpolated LMs, fit on the train split
# only. Conceptually related to bank's class-conditional log-likelihood-ratio legs
# (03c onward) but with real KN smoothing instead of bank's ad-hoc Laplace smoothing.
# Rare words (below MIN_LM_COUNT) are folded into <UNK> to keep vocabulary/fitting
# tractable -- standard practice for n-gram LMs, not specific to this project.

LM_ORDER = 3
MIN_LM_COUNT = 3
UNK_TOKEN = "<UNK>"
NLM = 3
LM_PERPLEXITY_NAMES = ["lm_perplexity_human", "lm_perplexity_ai", "lm_perplexity_logratio"]


def _lm_tokenize(text):
    return _word_re.findall(str(text).lower())


def _fold_rare(token_lists, min_count):
    counts = Counter(w for toks in token_lists for w in toks)
    keep = {w for w, c in counts.items() if c >= min_count}
    return [[w if w in keep else UNK_TOKEN for w in toks] for toks in token_lists]


def _fit_kn_lm(texts, order=LM_ORDER, min_count=MIN_LM_COUNT):
    from nltk.lm import KneserNeyInterpolated
    from nltk.lm.preprocessing import padded_everygram_pipeline

    token_lists = _fold_rare([_lm_tokenize(t) for t in texts], min_count)
    train_data, vocab = padded_everygram_pipeline(order, token_lists)
    lm = KneserNeyInterpolated(order)
    lm.fit(train_data, vocab)
    return lm


def _doc_perplexity(lm, tokens, order=LM_ORDER):
    if not tokens:
        return 1e6
    from nltk.util import ngrams
    from nltk.lm.preprocessing import pad_both_ends
    padded = list(pad_both_ends(tokens, n=order))
    grams = list(ngrams(padded, order))
    if not grams:
        return 1e6
    try:
        pp = lm.perplexity(grams)
    except (ZeroDivisionError, ValueError):
        return 1e6
    if not np.isfinite(pp):
        return 1e6
    return float(pp)


def build_lm_perplexity(texts_tr, y_tr, texts_other):
    texts_tr = np.asarray(texts_tr)
    y_tr = np.asarray(y_tr)
    lm_human = _fit_kn_lm(texts_tr[y_tr == 0])
    lm_ai = _fit_kn_lm(texts_tr[y_tr == 1])

    def feats(T):
        out = np.zeros((len(T), NLM))
        for i, t in enumerate(T):
            toks = _lm_tokenize(t)
            pp_h = _doc_perplexity(lm_human, toks)
            pp_a = _doc_perplexity(lm_ai, toks)
            out[i] = [pp_h, pp_a, np.log(pp_h + 1e-9) - np.log(pp_a + 1e-9)]
        return out

    return feats(texts_tr), [feats(T) for T in texts_other]
