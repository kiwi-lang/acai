"""Shared test setup."""

import os

# Tests must not depend on the machine they run on: no machine profile (acai/machines/*.yaml)
# under the configs they load, unless a test sets ACAI_MACHINE itself.
os.environ.setdefault("ACAI_MACHINE", "none")
