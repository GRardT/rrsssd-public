"""Let the suite run without downloading torch and an embedding model."""

import importlib.util
import sys
import types

if importlib.util.find_spec("sentence_transformers") is None:
    stub = types.ModuleType("sentence_transformers")
    stub.SentenceTransformer = object
    sys.modules["sentence_transformers"] = stub
