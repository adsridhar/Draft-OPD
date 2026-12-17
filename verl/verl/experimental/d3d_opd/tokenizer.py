"""Read Nano's Transformers-5 tokenizer export with the serving fork's TF4."""

import json
from pathlib import Path

from packaging.version import Version
from tokenizers import Tokenizer
from transformers import AutoTokenizer
from transformers import __version__ as transformers_version


def load_nano_tokenizer(path):
    path = Path(path)
    config = json.loads((path / "tokenizer_config.json").read_text())
    kwargs = {}
    extra = config.get("extra_special_tokens")
    if Version(transformers_version).major < 5 and isinstance(extra, list):
        # TF4 uses extra_special_tokens for named token attributes (a dict).
        # TF5 serializes the additional special-token list under that key.
        if not all(isinstance(token, str) for token in extra):
            raise ValueError("unsupported Nano extra-special-token representation")
        kwargs = {
            "extra_special_tokens": {},
            "additional_special_tokens": list(dict.fromkeys((config.get("additional_special_tokens") or []) + extra)),
        }
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True, trust_remote_code=True, **kwargs)
    if tokenizer.get_vocab() != Tokenizer.from_file(str(path / "tokenizer.json")).get_vocab():
        raise ValueError("Nano tokenizer compatibility loading changed token IDs")
    return tokenizer
