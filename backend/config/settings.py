"""Settings and environment configuration."""

import os
from pathlib import Path
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv(Path(__file__).parent.parent.parent / ".env")

# ----------------------------------------------------------------------------
# ENVIRONMENT & API

# Google Cloud / Gemini API
# Option 1: Use API Key (recommended for development)
GEMINI_API_KEY = os.getenv("GOOGLE_API_KEY", None)

# Option 2: Use Service Account (for production/Vertex AI)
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