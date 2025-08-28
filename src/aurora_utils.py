
import re, os, time, gc
import numpy as np
import pandas as pd
import joblib
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, f1_score, classification_report

# -------- Normalization for deduplication --------
_placeholder_re = re.compile(r"\{\{.*?\}\}")

def normalize_for_dedup(text: str) -> str:
    s = "" if pd.isna(text) else str(text).lower()
    s = _placeholder_re.sub(" ", s)
    s = re.sub(r"[^a-z\s]", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s

placeholder_re = re.compile(r"\{\{.*?\}\}")

def normalize_for_dedup(text: str) -> str:
    """Remove placeholders, normalize to letters/spaces, squash whitespace."""
    s = "" if pd.isna(text) else str(text).lower()
    s = _placeholder_re.sub(" ", s)   
    s = re.sub(r"[^a-z\s]", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s

def deduplicate_dataset(
    df: pd.DataFrame,
    instruction_col: str = "instruction",
    intent_col: str = "intent",
    conflict_strategy: str = "drop"  # or "majority" but drop is used as default
):
    """
    - Drop duplicates with the same normalized instruction, intent
    - Resolve conflicts where one normalized instruction maps to >1 intent
    """
    df1 = df.copy()
    df1["cleaned_instruction"] = df1[instruction_col].apply(normalize_for_dedup)

    rows_before = len(df1)

    df_exact = df1.drop_duplicates(subset=["cleaned_instruction", intent_col])
    dropped_exact_dupes = rows_before - len(df_exact)


    df1 = df_exact

    n_intents = df1.groupby("cleaned_instruction")[intent_col].nunique()
    conflicts = set(n_intents[n_intents > 1].index)

    if conflict_strategy == "drop":
        mask = df1["cleaned_instruction"].isin(conflicts)
        dropped_conflicting_rows = int(mask.sum())
        df1 = df1.loc[~mask].copy()

    elif conflict_strategy == "majority":
        majority = (
            df1.groupby(["cleaned_instruction", intent_col])
                .size().reset_index(name="n")
                .sort_values(["cleaned_instruction", "n"], ascending=[True, False])
                .drop_duplicates(subset="cleaned_instruction")
        )
        keep_map = dict(zip(majority["cleaned_instruction"], majority[intent_col]))
        df1 = df1[df1.apply(lambda r: keep_map[r["cleaned_instruction"]] == r[intent_col], axis=1)]
        df1 = df1.drop_duplicates(subset=["cleaned_instruction"]).copy()
        dropped_conflicting_rows = rows_before - len(df1)
    else:
        raise ValueError("conflict_strategy must be 'drop' or 'majority'")

    report = {
        "rows_before": rows_before,
        "rows_after": len(df1),
        "dropped_exact_dupes": int(dropped_exact_dupes),
        "n_conflicting_texts": len(conflicts),
        "dropped_conflicting_rows": int(dropped_conflicting_rows),
        "conflict_strategy": conflict_strategy,
    }

    df1 = df1.drop(columns=["cleaned_instruction"])

    return df1, report


# -------- Per-sample cleaner (robust to list/Series/scalar) --------
class TextCleaner(BaseEstimator, TransformerMixin):
    """Text cleaning function to remove placeholders and normalize text."""
    
    def __init__(self):
        self.pattern = re.compile(r"\{\{.*?\}\}")
        
    def fit(self, X, y=None):
        return self
    
    def transform(self, X):
        return X.apply(self._clean)
    
    def _clean(self, text):
        text = str(text).lower()
        text = self.pattern.sub(" ", text)        
        text = re.sub(r"[^a-z\s]", " ", text)  
        return re.sub(r"\s+", " ", text).strip()
    

# -------- preprocessing pipeline ----------------

def make_pipeline(model):
    return Pipeline([
        ("clean", TextCleaner()),
        ("tfidf", TfidfVectorizer(ngram_range=(1,2), max_features=50000, stop_words="english")),
        ("clf", model)
    ])

# -------- Evaluation with robust latency & SLA flag --------
def evaluate_model(pipe, X_train, y_train, X_test, y_test, name, save_as=None,
                   n_timing=200, warmup=5, random_state=42, sla_seconds=1.0):
    from sklearn.metrics import accuracy_score, f1_score, classification_report

    pipe.fit(X_train, y_train)
    yhat = pipe.predict(X_test)

    acc        = accuracy_score(y_test, yhat)
    macro_f1   = f1_score(y_test, yhat, average="macro")
    weighted_f1= f1_score(y_test, yhat, average="weighted")
    report     = classification_report(y_test, yhat, output_dict=True)

    _ = [pipe.predict(pd.Series([X_test.iloc[i]])) for i in range(min(warmup, len(X_test)))]

    # Robust single-sample latency (ms)
    rng = np.random.default_rng(random_state)
    idxs = rng.integers(low=0, high=len(X_test), size=min(n_timing, len(X_test)))
    times = []
    for i in idxs:
        s = X_test.iloc[i]
        gc.disable()
        t0 = time.perf_counter()
        _ = pipe.predict(pd.Series([s]))
        t1 = time.perf_counter()
        gc.enable()
        times.append((t1 - t0) * 1000.0)

    latency_ms_p50 = float(np.median(times))
    latency_ms_p95 = float(np.percentile(times, 95))
    latency_ms_mean= float(np.mean(times))
    latency_s_p95  = latency_ms_p95 / 1000.0
    sla_pass       = latency_s_p95 <= sla_seconds

    t0 = time.perf_counter()
    _ = pipe.predict(X_test)
    t1 = time.perf_counter()
    batch_secs = (t1 - t0)
    throughput_qps = float(len(X_test) / batch_secs) if batch_secs > 0 else float("inf")

    size_mb = None
    if save_as:
        joblib.dump(pipe, save_as, compress=3)
        size_mb = os.path.getsize(save_as) / 1e6

    print(f"\\n--- {name} ---")
    print(f"Accuracy      : {acc:.4f}")
    print(f"Macro-F1      : {macro_f1:.4f}")
    print(f"Weighted-F1   : {weighted_f1:.4f}")
    print(f"Latency       : p50={latency_ms_p50:.2f} ms | p95={latency_ms_p95:.2f} ms "
          f"({latency_s_p95:.4f} s p95) -> SLA(≤{sla_seconds:.1f}s): {'PASS' if sla_pass else 'FAIL'}")
    print(f"Throughput    : {throughput_qps:.1f} queries/sec")
    if size_mb is not None:
        print(f"Model size    : {size_mb:.2f} MB")

    return {
        "model": name,
        "accuracy": acc,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "latency_ms_p50": latency_ms_p50,
        "latency_ms_p95": latency_ms_p95,
        "latency_ms_mean": latency_ms_mean,
        "latency_s_p95": latency_s_p95,
        "throughput_qps": throughput_qps,
        "size_mb": size_mb,
        "sla_pass": sla_pass,
        "report": report,
    }
