"""Speech layer (phase 3, docs/impl-notes/phase3-plan.md): front end (audio -> features) and text layer
(token ids <-> text), bound from src/speech."""
from .._lokinfer import speech as _native  # noqa: F401
from ..text.tokenizer_data import convert as convert_tokenizer  # noqa: F401 (moved to the text layer)
