"""RAG with Citation Verification package."""

import os

# Avoid Windows hf-xet stalls and short read timeouts when downloading HF models.
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "120")
os.environ.setdefault("HF_HUB_ETAG_TIMEOUT", "60")
