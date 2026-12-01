"""Shared test-process initialization."""

# Atlas configures CPU parallelism through XLA_FLAGS at import time. Pytest
# imports this file before collecting test modules, many of which import JAX.
import atlas
