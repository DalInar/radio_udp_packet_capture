import os
import uuid

import pytest


@pytest.fixture
def shm_name():
    """Unique shared-memory name prefix per test."""
    return f"vrtcap_test_{os.getpid()}_{uuid.uuid4().hex[:8]}"
