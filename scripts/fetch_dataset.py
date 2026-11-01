"""Download the MASTOURI-TUN-BAC-MATH corpus (620 Tunisian Baccalaureate exercises) into data/.

The dataset is gated on the Hugging Face Hub: request access at
https://huggingface.co/datasets/emna04/MASTOURI-TUN-BAC-MATH, then

    pip install huggingface_hub
    HF_TOKEN=<your token> python scripts/fetch_dataset.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.rag.corpus import CORPUS_FILENAMES, HF_DATASET, fetch_corpus  # noqa: E402

if __name__ == "__main__":
    data_dir = ROOT / "data"
    target = data_dir / CORPUS_FILENAMES[0]
    if target.exists():
        print(f"already present: {target}")
        sys.exit(0)
    path = fetch_corpus(str(data_dir))
    if not path:
        sys.exit(f"download failed: install huggingface_hub, request access to {HF_DATASET} and set HF_TOKEN")
    print(f"saved: {path}")
