"""Settings and environment configuration."""

import os
from pathlib import Path

# ----------------------------------------------------------------------------
# ENVIRONMENT & API

# Google Cloud / Vertex AI
GOOGLE_APPLICATION_CREDENTIALS = os.getenv(
    "GOOGLE_APPLICATION_CREDENTIALS",
    str(Path(__file__).parent.parent.parent / "service_account_key.json"),
)

# ----------------------------------------------------------------------------
# LOGGING
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")
LOG_FORMAT = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"

# ----------------------------------------------------------------------------
# DATA PATHS
DATA_PATH = Path(__file__).parent.parent / "data" / "raw_data" / "cardiovascular_diseases.csv"