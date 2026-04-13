from .llm_client import *  # backward-compatible shim
from .llm_client import OllamaClient as _BaseOllamaClient


class OllamaClient(_BaseOllamaClient):
    pass
