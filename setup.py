"""
setup.py — Run ONCE before competition (needs network).
Downloads cross-encoder model to local HuggingFace cache.
During ranking: model loads from cache in offline mode, no network needed.

Usage: uv run python setup.py
"""
import os
from sentence_transformers import CrossEncoder

MODEL = "cross-encoder/ms-marco-TinyBERT-L-2-v2"

print(f"Downloading {MODEL} ...")
model = CrossEncoder(MODEL)
test_score = model.predict([("test query", "test passage")])
print(f"Model downloaded. Test score: {test_score[0]:.4f}")

# Verify it loads fully offline (this is exactly what rank.py does)
print("Verifying offline load ...")
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_HUB_OFFLINE"]       = "1"
os.environ["HF_DATASETS_OFFLINE"]  = "1"
CrossEncoder(MODEL)
print("Offline load OK. Setup complete. rank.py will run with no network.")
