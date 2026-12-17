import json

from d3d_opd.tokenizer import load_nano_tokenizer
from tokenizers import Tokenizer, models
from transformers import PreTrainedTokenizerFast


def test_tf5_extra_special_tokens_preserve_vocabulary(tmp_path):
    raw = Tokenizer(models.WordLevel({"[UNK]": 0, "hello": 1, "[MASK]": 2}, unk_token="[UNK]"))
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=raw, unk_token="[UNK]", additional_special_tokens=["[MASK]"])
    tokenizer.save_pretrained(tmp_path)
    config_path = tmp_path / "tokenizer_config.json"
    config = json.loads(config_path.read_text())
    config.pop("additional_special_tokens", None)
    config["extra_special_tokens"] = ["[MASK]"]
    config_path.write_text(json.dumps(config))
    loaded = load_nano_tokenizer(tmp_path)
    assert loaded.get_vocab() == tokenizer.get_vocab()
    assert loaded.convert_tokens_to_ids("[MASK]") == 2
    assert "[MASK]" in loaded.all_special_tokens
