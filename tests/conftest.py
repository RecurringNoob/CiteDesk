import logging
import os

# Use the small spaCy model in tests (CI-friendly); production default is en_core_web_lg.
os.environ.setdefault("PRESIDIO_SPACY_MODEL", "en_core_web_sm")
logging.getLogger("tldextract").setLevel(logging.CRITICAL)

import pytest

from citedesk.calibration import Calibrator, set_calibrator
from citedesk.pipeline.retrieval import set_resources


@pytest.fixture(autouse=True)
def _isolate_global_state():
    """Every test starts with identity calibration and no injected retrieval resources."""
    set_calibrator(Calibrator())  # identity, regardless of any data/calibration.json
    set_resources(None)
    yield
    set_calibrator(None)
    set_resources(None)
