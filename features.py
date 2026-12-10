"""
features.py
-----------
Feature engineering, deterministic sentiment analysis, TF-IDF + StandardScaler
pipeline (leakage-free), CSV normalization, and built-in realistic dataset generation.

Label Convention:
    0 -> Genuine review
    1 -> Suspicious / Fake review
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler

# ---------------------------------------------------------------------------
# Behavioral feature definitions (order is preserved across training & inference)
# ---------------------------------------------------------------------------
BEHAVIORAL_FEATURE_NAMES: List[str] = [
    "star_rating",
    "word_count",
    "char_count",
    "exclamation_count",
    "uppercase_ratio",
    "sentiment_score",
    "rating_sentiment_mismatch",
]

# ---------------------------------------------------------------------------
# Self-contained lexicon for zero-dependency sentiment scoring (works offline)
# ---------------------------------------------------------------------------
POSITIVE_LEXICON: Dict[str, float] = {
    "good": 0.6, "great": 0.8, "excellent": 0.95, "amazing": 0.95,
    "awesome": 0.9, "fantastic": 0.9, "wonderful": 0.9, "perfect": 0.95,
    "love": 0.85, "loved": 0.85, "loving": 0.8, "best": 0.9, "nice": 0.55,
    "solid": 0.6, "sturdy": 0.65, "reliable": 0.7, "comfortable": 0.65,
    "smooth": 0.6, "fast": 0.55, "quick": 0.5, "clean": 0.55, "sharp": 0.55,
    "bright": 0.5, "quiet": 0.5, "durable": 0.7, "worth": 0.6, "helpful": 0.6,
    "easy": 0.55, "impressed": 0.75, "recommend": 0.75, "recommended": 0.75,
    "satisfied": 0.7, "happy": 0.7, "pleased": 0.65, "flawless": 0.9,
    "flawlessly": 0.9, "superb": 0.9, "brilliant": 0.85, "incredible": 0.9,
    "miracle": 0.9, "unbelievable": 0.85, "phenomenal": 0.9, "decent": 0.4,
    "fine": 0.35, "works": 0.45, "well": 0.45, "accurate": 0.6, "crispy": 0.5,
    "compact": 0.4, "lightweight": 0.45, "affordable": 0.55, "value": 0.5,
    "sleek": 0.55, "enjoy": 0.65, "enjoyed": 0.7, "top": 0.6, "favorite": 0.8,
}

NEGATIVE_LEXICON: Dict[str, float] = {
    "bad": -0.7, "terrible": -0.95, "awful": -0.95, "horrible": -0.95,
    "worst": -0.95, "poor": -0.75, "broken": -0.85, "broke": -0.85,
    "useless": -0.9, "worthless": -0.95, "waste": -0.85, "wasted": -0.85,
    "scam": -0.95, "fake": -0.85, "cheap": -0.65, "flimsy": -0.75,
    "defective": -0.9, "damaged": -0.8, "stopped": -0.6, "dead": -0.85,
    "fail": -0.8, "failed": -0.8, "disappointed": -0.8, "disappointing": -0.8,
    "disappointment": -0.85, "hate": -0.9, "hated": -0.9, "annoying": -0.65,
    "slow": -0.55, "noisy": -0.55, "loud": -0.45, "leaks": -0.75,
    "leaked": -0.75, "overheats": -0.8, "overheating": -0.8, "uncomfortable": -0.7,
    "return": -0.5, "returned": -0.6, "refund": -0.65, "regret": -0.8,
    "junk": -0.9, "garbage": -0.95, "trash": -0.95, "pathetic": -0.9,
    "missing": -0.6, "scratched": -0.6, "cracked": -0.75, "stiff": -0.4,
    "mediocre": -0.45, "underwhelming": -0.55, "problem": -0.55, "issue": -0.5,
    "issues": -0.55, "buggy": -0.7, "unusable": -0.9, "never": -0.35,
}

NEGATIONS = {"not", "no", "never", "neither", "hardly", "barely", "dont", "don't", "didnt", "didn't", "isnt", "isn't", "wasnt", "wasn't", "wont", "won't"}
INTENSIFIERS = {"very": 1.3, "extremely": 1.45, "super": 1.35, "really": 1.25, "totally": 1.35, "absolutely": 1.4, "completely": 1.35, "so": 1.2}


def compute_sentiment_score(text: str) -> float:
    """
    Compute a deterministic sentiment polarity score in [-1.0, +1.0].
    Handles negation (e.g., 'not good' -> negative) and intensifiers ('very durable').
    """
    if not isinstance(text, str) or not text.strip():
        return 0.0

    tokens = re.findall(r"[a-zA-Z']+", text.lower())
    if not tokens:
        return 0.0

    scores: List[float] = []
    for i, tok in enumerate(tokens):
        base = POSITIVE_LEXICON.get(tok, NEGATIVE_LEXICON.get(tok, 0.0))
        if base == 0.0:
            continue

        # Look back up to 2 tokens for negation or intensifier
        multiplier = 1.0
        negated = False
        window_start = max(0, i - 2)
        for prev in tokens[window_start:i]:
            if prev in NEGATIONS:
                negated = True
            if prev in INTENSIFIERS:
                multiplier *= INTENSIFIERS[prev]

        val = base * multiplier
        if negated:
            val = -0.8 * val
        scores.append(val)

    if not scores:
        return 0.0

    # Smooth compression into [-1.0, +1.0] using tanh on summed polarity
    total = float(np.sum(scores))
    normalized = float(np.tanh(total / 2.2))
    return round(normalized, 4)


def extract_single_behavioral_features(review_text: str, star_rating: float) -> Dict[str, float]:
    """Extract all 7 engineered behavioral/metadata features from a single review."""
    text = "" if review_text is None else str(review_text)
    rating = float(np.clip(float(star_rating), 1.0, 5.0))

    words = re.findall(r"\b\w+\b", text)
    word_count = float(len(words))
    char_count = float(len(text.strip()))
    exclamation_count = float(text.count("!"))

    alpha_chars = [ch for ch in text if ch.isalpha()]
    if alpha_chars:
        upper_chars = sum(1 for ch in alpha_chars if ch.isupper())
        uppercase_ratio = float(upper_chars / len(alpha_chars))
    else:
        uppercase_ratio = 0.0

    sentiment_score = compute_sentiment_score(text)

    # Map star rating [1..5] linearly to [-1.0..+1.0] to compare directly against sentiment
    expected_sentiment = (rating - 3.0) / 2.0
    rating_sentiment_mismatch = float(abs(expected_sentiment - sentiment_score))

    return {
        "star_rating": round(rating, 2),
        "word_count": word_count,
        "char_count": char_count,
        "exclamation_count": exclamation_count,
        "uppercase_ratio": round(uppercase_ratio, 4),
        "sentiment_score": round(sentiment_score, 4),
        "rating_sentiment_mismatch": round(rating_sentiment_mismatch, 4),
    }


def extract_behavioral_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Vectorized/batch wrapper producing a DataFrame of the 7 behavioral features."""
    rows = [
        extract_single_behavioral_features(txt, rating)
        for txt, rating in zip(df["review_text"], df["star_rating"])
    ]
    return pd.DataFrame(rows, columns=BEHAVIORAL_FEATURE_NAMES)


@dataclass
class FeaturePipeline:
    """
    Combines TF-IDF text representation with StandardScaler-normalized behavioral features.
    Fitted ONLY on the training split to prevent data leakage.
    """

    max_tfidf_features: int = 250
    tfidf: Optional[TfidfVectorizer] = None
    scaler: Optional[StandardScaler] = None
    feature_names: Optional[List[str]] = None

    def fit(self, df_train: pd.DataFrame) -> "FeaturePipeline":
        self.tfidf = TfidfVectorizer(
            max_features=self.max_tfidf_features,
            ngram_range=(1, 2),
            stop_words="english",
            min_df=2,
            sublinear_tf=True,
        )
        self.scaler = StandardScaler()

        texts = df_train["review_text"].fillna("").astype(str).tolist()
        self.tfidf.fit(texts)

        beh_df = extract_behavioral_dataframe(df_train)
        self.scaler.fit(beh_df.values.astype(np.float32))

        tfidf_names = [f"tfidf:{tok}" for tok in self.tfidf.get_feature_names_out()]
        self.feature_names = tfidf_names + BEHAVIORAL_FEATURE_NAMES
        return self

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        if self.tfidf is None or self.scaler is None:
            raise RuntimeError("FeaturePipeline must be fitted before calling transform().")

        texts = df["review_text"].fillna("").astype(str).tolist()
        tfidf_matrix = self.tfidf.transform(texts).toarray().astype(np.float32)

        beh_df = extract_behavioral_dataframe(df)
        beh_scaled = self.scaler.transform(beh_df.values.astype(np.float32)).astype(np.float32)

        return np.hstack([tfidf_matrix, beh_scaled]).astype(np.float32)

    def fit_transform(self, df_train: pd.DataFrame) -> np.ndarray:
        return self.fit(df_train).transform(df_train)

    @property
    def input_dim(self) -> int:
        if self.feature_names is None:
            raise RuntimeError("FeaturePipeline has not been fitted yet.")
        return len(self.feature_names)

    def save(self, path: Path | str) -> None:
        joblib.dump(self, Path(path))

    @staticmethod
    def load(path: Path | str) -> "FeaturePipeline":
        return joblib.load(Path(path))


def standardize_review_dataframe(df: pd.DataFrame, require_label: bool = False) -> pd.DataFrame:
    """
    Normalize column names from user-supplied CSVs into standard schema:
        review_text (str), star_rating (float), and optionally label (int: 0/1).
    """
    out = df.copy()
    col_map: Dict[str, str] = {}
    lower_cols = {c.lower().strip(): c for c in out.columns}

    # Find review text column
    for alias in ("review_text", "text", "review", "comment", "body", "content"):
        if alias in lower_cols:
            col_map[lower_cols[alias]] = "review_text"
            break

    # Find star rating column
    for alias in ("star_rating", "rating", "stars", "score"):
        if alias in lower_cols:
            col_map[lower_cols[alias]] = "star_rating"
            break

    # Find optional ground-truth label column
    for alias in ("label", "is_fake", "suspicious", "fake", "target", "class"):
        if alias in lower_cols:
            col_map[lower_cols[alias]] = "label"
            break

    out = out.rename(columns=col_map)

    if "review_text" not in out.columns or "star_rating" not in out.columns:
        raise ValueError(
            "CSV must contain a text column ('review_text', 'text', or 'review') "
            "and a rating column ('star_rating', 'rating', or 'stars')."
        )

    out["review_text"] = out["review_text"].fillna("").astype(str)
    out["star_rating"] = pd.to_numeric(out["star_rating"], errors="coerce").fillna(3.0).clip(1.0, 5.0)

    # Drop completely empty reviews
    out = out[out["review_text"].str.strip().str.len() > 0].reset_index(drop=True)

    if require_label:
        if "label" not in out.columns:
            raise ValueError(
                "Training CSV must include a binary 'label' column (0 = Genuine, 1 = Suspicious)."
            )
        if out["label"].dtype == object:
            mapped = (
                out["label"]
                .astype(str)
                .str.strip()
                .str.lower()
                .map({"0": 0, "genuine": 0, "real": 0, "1": 1, "suspicious": 1, "fake": 1})
            )
            if mapped.isna().any():
                raise ValueError("String labels must be 'Genuine'/'Real' (0) or 'Suspicious'/'Fake' (1).")
            out["label"] = mapped.astype(int)
        else:
            out["label"] = pd.to_numeric(out["label"], errors="raise").astype(int)

        if not set(out["label"].unique()).issubset({0, 1}):
            raise ValueError("Labels must only contain 0 (Genuine) and 1 (Suspicious).")

    return out


# ---------------------------------------------------------------------------
# Realistic Built-in Dataset Generator (Zero-Friction Execution)
# ---------------------------------------------------------------------------
def generate_sample_dataset(n_samples: int = 1500, seed: int = 42) -> pd.DataFrame:
    """
    Generate a realistic, compositionally diverse product review dataset with shared
    vocabulary and non-linear authenticity cues:
      - Genuine reviews (label=0): varied ratings (1..5), shared everyday words
        ('great', 'amazing', 'terrible', 'quality', 'love', 'money'), concrete usage
        details, natural punctuation, and occasional genuine enthusiasm.
      - Suspicious reviews (label=1):
          1) Over-hyped / paid-style spam (exclamation bursts, ALL CAPS, superlatives)
          2) Subtle incentivized / generic hype (natural casing, vague praise, promo hints)
          3) Rating-vs-sentiment mismatch (high stars + complaint, or low stars + praise)
      Includes realistic vocabulary overlap and ~6% hard/ambiguous edge cases so
      models cannot memorize fixed templates—allowing Regularized ANN vs. Logistic
      Regression vs. Unregularized ANN (overfitting ablation) to behave realistically.
    """
    rng = np.random.default_rng(seed)

    products = [
        "wireless earbuds", "mechanical keyboard", "coffee maker", "running shoes",
        "laptop stand", "smartwatch", "air fryer", "desk lamp", "blender", "backpack",
        "phone charger", "bluetooth speaker", "water bottle", "gaming mouse", "monitor",
        "usb hub", "webcam", "office chair", "electric kettle", "tablet case",
    ]
    adjectives = ["compact", "sleek", "lightweight", "black", "updated", "portable", "everyday", "matte", "budget", "slim"]
    time_refs = ["after two weeks", "after a month", "since Tuesday", "for daily commuting", "at my office", "on a weekend trip", "in my kitchen", "at home"]

    # Shared building blocks with realistic vocabulary overlap
    gen_openers_pos = [
        "Picked up this {adj} {prod} {tref}",
        "Been using this {prod} {tref}",
        "Ordered the {adj} {prod} last week",
        "Got this {prod} for work",
        "Great {adj} {prod} overall",
        "Really happy with this {prod}",
    ]
    gen_mids_pos = [
        "and the battery lasts around eight hours on medium volume",
        "and the hinge feels sturdy on my desk without wobbling",
        "and setup took under five minutes with stable Bluetooth",
        "and the stitching looks neat even after light rain",
        "and it heats evenly while staying easy to rinse",
        "and the buttons have a crisp feel without being noisy",
        "and shipping arrived in three days with intact packaging",
        "and build quality feels solid for the price I paid",
        "and it charges quickly without getting overly warm",
        "and performance has been reliable every single day",
    ]
    gen_closers_pos = [
        "Manual could be clearer, though it works well.",
        "Slightly heavier than expected, but solid overall.",
        "Wish the cable were longer, yet no real complaints.",
        "Would recommend it to anyone needing a dependable option.",
        "Worth the money for regular daily use.",
        "Works great so far!",
        "Does everything I needed cleanly.",
    ]

    gen_mid_reviews = [
        "The {adj} {prod} is decent for the price. Works fine {tref}, though plastic feels average.",
        "Mixed feelings about this {prod}. Good battery life, slightly stiff controls.",
        "Average {prod} overall. Setup was easy, nothing amazing, gets the job done.",
        "Fair value {prod} {tref}. Arrived quickly and works properly, though build quality is mediocre.",
        "Okay {prod}. Not bad for basic tasks, just a little noisy on high settings.",
    ]

    gen_neg_reviews = [
        "Disappointed with this {prod}. Stopped working {tref} and support never replied.",
        "Poor quality {prod}. The latch cracked during normal use so I returned it.",
        "Not worth the money. My {prod} overheats within ten minutes and smells like hot plastic.",
        "Terrible experience with the {prod}. Missing parts in the box and the switch feels loose.",
        "Battery drains fast on this {prod} and the connection drops every few minutes.",
        "Broke right {tref}. Very flimsy material for the price.",
    ]

    # Suspicious components
    hype_openers = [
        "BEST {PROD} EVER", "OMG AMAZING {PROD}", "BUY THIS {PROD} RIGHT NOW",
        "LIFE CHANGING {PROD}", "100% PERFECT {PROD}", "UNBELIEVABLE {PROD}",
        "FIVE STARS ALL THE WAY", "MUST BUY {PROD}",
    ]
    hype_bodies = [
        "so awesome so good works flawlessly miracle item tell everyone",
        "best purchase in my entire life nothing else compares incredible quality",
        "perfect in every single way super fast super clean super amazing",
        "everybody needs this immediately total game changer zero flaws",
        "seller is awesome fast shipping best deal ever buy ten of them",
    ]
    subtle_astroturf = [
        "This {adj} {prod} exceeded every expectation and works like magic! Truly a must have item for anyone.",
        "Amazing {prod}, best deal online and top quality craftsmanship. Everyone in my family bought one!",
        "Incredible {adj} {prod}, works flawlessly right out of the box and feels way more expensive!",
        "Such a phenomenal {prod}! Changed my routine overnight, definitely buy from this seller.",
        "Best {prod} I have ever owned, totally flawless quality and super fast shipping, five stars!",
        "Love this {adj} {prod} so much, best value on the internet and works like a dream!",
    ]
    promo_spam = [
        "Great {prod}!! Seller promised a free gift card for leaving a 5 star review!!",
        "NICE {PROD}!!! Received full refund coupon after posting five stars! MUST BUY!",
        "Amazing {prod}!! Use promo code SAVE50 for an instant bonus gift!!",
        "Super {prod}!! Contacted by vendor to rate 5 stars for free warranty extension!!",
    ]
    mismatch_neg_text = [
        "Terrible {prod}, broke on day one. Total waste of money and completely useless.",
        "Horrible quality. Defective {prod} arrived scratched and would not turn on.",
        "Worst purchase this year. Flimsy {prod}, noisy motor, returning immediately.",
        "Awful {prod}, completely dead out of the box. Do not waste cash on this junk.",
    ]
    mismatch_pos_text = [
        "Amazing {prod}, works flawlessly every day and feels very sturdy.",
        "Excellent quality and super comfortable {prod}, honestly really impressed with it.",
        "Great build, fast performance, and very reliable {prod} so far. Highly recommend.",
        "Love this {prod}, smooth operation and solid battery life for daily work.",
    ]

    # Random vocabulary tokens added occasionally to induce realistic lexical noise
    filler_phrases = [
        "bought on sale", "gift for a cousin", "second time ordering", "color matches photos",
        "box was slightly scuffed", "used all weekend", "checked online specs first",
        "delivery driver left it at porch", "fits nicely on my shelf", "lightweight enough to carry",
    ]

    # Shared vocabulary pools so TF-IDF words alone cannot linearly separate classes
    shared_praise = [
        "really love this", "works great for me", "very happy with this",
        "amazing quality overall", "best one I bought", "super pleased with it",
        "totally worth the money", "definitely recommend this",
    ]
    shared_complaints = [
        "disappointed with the build", "stopped working properly", "felt flimsy in hand",
        "not worth the price", "battery drains too fast", "had issues from day one",
    ]

    records: List[Dict[str, object]] = []
    n_genuine = n_samples // 2
    n_suspicious = n_samples - n_genuine

    # --- Generate Genuine (label=0) ---
    for _ in range(n_genuine):
        prod = str(rng.choice(products))
        adj = str(rng.choice(adjectives))
        tref = str(rng.choice(time_refs))
        filler = f" ({rng.choice(filler_phrases)})" if rng.random() < 0.30 else ""
        praise = str(rng.choice(shared_praise))
        comp = str(rng.choice(shared_complaints))
        bucket = rng.random()

        if bucket < 0.55:
            rating = int(rng.choice([4, 5], p=[0.45, 0.55]))
            op = str(rng.choice(gen_openers_pos)).format(prod=prod, adj=adj, tref=tref)
            mid = str(rng.choice(gen_mids_pos))
            cl = str(rng.choice(gen_closers_pos))
            if rng.random() < 0.22:
                # Enthusiastic genuine buyer using shared hype words and '!'
                text = f"{praise.capitalize()} {adj} {prod}! {mid.capitalize()}{filler}."
            else:
                text = f"{op} {mid}{filler}. {cl}"
            # Mild genuine complaint on a 4-star review (creates subtle mismatch overlap)
            if rating == 4 and rng.random() < 0.14:
                text = f"{praise.capitalize()} {prod}, though {comp} {tref}."
        elif bucket < 0.78:
            rating = 3
            text = str(rng.choice(gen_mid_reviews)).format(prod=prod, adj=adj, tref=tref) + filler
        else:
            rating = int(rng.choice([1, 2], p=[0.55, 0.45]))
            text = str(rng.choice(gen_neg_reviews)).format(prod=prod, adj=adj, tref=tref) + filler
            if rng.random() < 0.20:
                text += f" {comp.capitalize()}!"

        # Natural short genuine reviews & realistic ambiguity (~10% overlap with short spam)
        r_edge = rng.random()
        if r_edge < 0.08:
            rating = int(rng.choice([4, 5]))
            text = f"{praise.capitalize()} {prod}, arrived fast!!"
        elif r_edge < 0.13:
            # Genuine short 5-star or accidental rating slip
            rating = int(rng.choice([1, 5]))
            text = f"The {adj} {prod} {comp} {tref}."

        records.append({"review_text": text, "star_rating": rating, "label": 0})

    # --- Generate Suspicious / Fake (label=1) ---
    for _ in range(n_suspicious):
        prod = str(rng.choice(products))
        adj = str(rng.choice(adjectives))
        tref = str(rng.choice(time_refs))
        filler = f" ({rng.choice(filler_phrases)})" if rng.random() < 0.25 else ""
        praise = str(rng.choice(shared_praise))
        comp = str(rng.choice(shared_complaints))
        subtype = rng.random()

        if subtype < 0.26:
            opener = str(rng.choice(hype_openers)).format(PROD=prod.upper())
            body = str(rng.choice(hype_bodies))
            bangs = "!" * int(rng.integers(3, 8))
            rating = int(rng.choice([5, 4], p=[0.88, 0.12]))
            text = f"{opener}{bangs} {body.upper() if rng.random() < 0.45 else body}{bangs}"
        elif subtype < 0.54:
            rating = int(rng.choice([5, 4], p=[0.85, 0.15]))
            if rng.random() < 0.45:
                # Subtle short hype sharing genuine vocabulary
                text = f"{praise.capitalize()} {prod}!! {praise.capitalize()}!!"
            else:
                text = str(rng.choice(subtle_astroturf)).format(prod=prod, adj=adj) + filler
        elif subtype < 0.82:
            if rng.random() < 0.58:
                rating = int(rng.choice([5, 4], p=[0.75, 0.25]))
                text = str(rng.choice(mismatch_neg_text)).format(prod=prod) + filler
            else:
                rating = int(rng.choice([1, 2], p=[0.75, 0.25]))
                text = str(rng.choice(mismatch_pos_text)).format(prod=prod) + filler
        else:
            rating = 5
            text = str(rng.choice(promo_spam)).format(prod=prod, PROD=prod.upper())

        # Realistic paid reviews written in natural style (~9% overlap)
        r_edge = rng.random()
        if r_edge < 0.06:
            rating = 5
            text = f"{praise.capitalize()} {prod}, arrived fast and works nicely {tref}."
        elif r_edge < 0.09:
            rating = 4
            text = f"The {adj} {prod} works well {tref}, {comp}."

        records.append({"review_text": text, "star_rating": rating, "label": 1})

    df = pd.DataFrame(records)

    # Introduce ~5% realistic human borderline ambiguity (identical phrasing patterns
    # or noisy rating slips) so no model achieves an artificial 100% and
    # unregularized ANN memorization visibly degrades validation loss.
    flip_mask = rng.random(len(df)) < 0.05
    df.loc[flip_mask, "label"] = 1 - df.loc[flip_mask, "label"]

    df = df.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    return df


def generate_audit_sample_batch(n_samples: int = 40, seed: int = 99) -> pd.DataFrame:
    """Generate an unlabeled realistic batch of reviews for Tab 2 Bulk CSV Audit."""
    df = generate_sample_dataset(n_samples=n_samples, seed=seed)
    return df[["review_text", "star_rating"]].reset_index(drop=True)
