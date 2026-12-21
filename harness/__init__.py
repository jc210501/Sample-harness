"""A small, local, governed agent harness.

Every model-requested action goes through one broker that checks grants,
validates input, applies policy, asks for approval when needed, and writes a
redacted audit record.
"""

__version__ = "0.1.0"
