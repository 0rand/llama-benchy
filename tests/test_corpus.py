import sys
import types

from llama_benchy.corpus import LightweightTokenizer, TekkenTokenizer, TokenizedCorpus, _tekken_path


class _FakeEncoding:
    def __init__(self, ids):
        self.ids = ids


class _FakeRawTokenizer:
    def __init__(self):
        self.encode_calls = []
        self.decode_calls = []

    def encode(self, text, add_special_tokens=False):
        self.encode_calls.append((text, add_special_tokens))
        return _FakeEncoding([1, 2, 3])

    def decode(self, token_ids, skip_special_tokens=True):
        self.decode_calls.append((token_ids, skip_special_tokens))
        return "decoded"


def _install_tokenizers(monkeypatch, tokenizer_cls):
    monkeypatch.setitem(
        sys.modules,
        "tokenizers",
        types.SimpleNamespace(Tokenizer=tokenizer_cls),
    )


def _install_transformers(monkeypatch, auto_tokenizer_cls):
    monkeypatch.setitem(
        sys.modules,
        "transformers",
        types.SimpleNamespace(AutoTokenizer=auto_tokenizer_cls),
    )


def test_lightweight_tokenizer_matches_transformers_encode_decode_shape(monkeypatch):
    raw = _FakeRawTokenizer()

    class FakeTokenizer:
        @staticmethod
        def from_pretrained(name):
            assert name == "repo/model"
            return raw

    _install_tokenizers(monkeypatch, FakeTokenizer)

    tokenizer = LightweightTokenizer.from_pretrained("repo/model")

    assert tokenizer.encode("hello", add_special_tokens=False) == [1, 2, 3]
    assert tokenizer.decode([1, 2, 3]) == "decoded"
    assert raw.encode_calls == [("hello", False)]
    assert raw.decode_calls == [([1, 2, 3], False)]


def test_get_tokenizer_uses_lightweight_backend_without_transformers(monkeypatch):
    class FakeTokenizer:
        @staticmethod
        def from_pretrained(name):
            return _FakeRawTokenizer()

    class FakeAutoTokenizer:
        calls = []

        @classmethod
        def from_pretrained(cls, *args, **kwargs):
            cls.calls.append((args, kwargs))
            return object()

    _install_tokenizers(monkeypatch, FakeTokenizer)
    _install_transformers(monkeypatch, FakeAutoTokenizer)

    corpus = TokenizedCorpus.__new__(TokenizedCorpus)
    tokenizer = corpus._get_tokenizer("repo/model")

    assert isinstance(tokenizer, LightweightTokenizer)
    assert FakeAutoTokenizer.calls == []


def test_get_tokenizer_lazily_uses_transformers_when_lightweight_fails(monkeypatch):
    class FakeTokenizer:
        @staticmethod
        def from_pretrained(name):
            raise RuntimeError("missing tokenizer.json")

    class FakeAutoTokenizer:
        calls = []
        tokenizer = object()

        @classmethod
        def from_pretrained(cls, *args, **kwargs):
            cls.calls.append((args, kwargs))
            return cls.tokenizer

    _install_tokenizers(monkeypatch, FakeTokenizer)
    _install_transformers(monkeypatch, FakeAutoTokenizer)

    corpus = TokenizedCorpus.__new__(TokenizedCorpus)
    tokenizer = corpus._get_tokenizer("repo/model")

    assert tokenizer is FakeAutoTokenizer.tokenizer
    assert FakeAutoTokenizer.calls == [
        (("repo/model",), {"use_fast": True, "trust_remote_code": False})
    ]


def test_get_tokenizer_falls_back_to_lightweight_gpt2(monkeypatch):
    class FakeTokenizer:
        calls = []

        @classmethod
        def from_pretrained(cls, name):
            cls.calls.append(name)
            if name == "repo/model":
                raise RuntimeError("missing tokenizer.json")
            return _FakeRawTokenizer()

    class FakeAutoTokenizer:
        calls = []

        @classmethod
        def from_pretrained(cls, *args, **kwargs):
            cls.calls.append((args, kwargs))
            raise MemoryError("too large")

    _install_tokenizers(monkeypatch, FakeTokenizer)
    _install_transformers(monkeypatch, FakeAutoTokenizer)

    corpus = TokenizedCorpus.__new__(TokenizedCorpus)
    tokenizer = corpus._get_tokenizer("repo/model")

    assert isinstance(tokenizer, LightweightTokenizer)
    assert FakeTokenizer.calls == ["repo/model", "gpt2"]
    assert FakeAutoTokenizer.calls == [
        (("repo/model",), {"use_fast": True, "trust_remote_code": False})
    ]


def test_tekken_path_finds_pack_dir_and_file(tmp_path):
    pack = tmp_path / "pack"
    pack.mkdir()
    (pack / "tekken.json").write_text("{}")

    assert _tekken_path(str(pack)) == str(pack / "tekken.json")
    assert _tekken_path(str(pack / "tekken.json")) == str(pack / "tekken.json")
    assert _tekken_path(str(tmp_path)) is None


def test_get_tokenizer_uses_tekken_for_mistral_pack(monkeypatch, tmp_path):
    pack = tmp_path / "pack"
    pack.mkdir()
    (pack / "tekken.json").write_text("{}")

    class FakeTekkenizer:
        def encode(self, text, bos=False, eos=False):
            assert bos is False and eos is False
            return [10, 11]

        def decode(self, ids):
            return "decoded"

    class FakeMistralTokenizer:
        @staticmethod
        def from_file(path):
            assert path == str(pack / "tekken.json")
            return types.SimpleNamespace(
                instruct_tokenizer=types.SimpleNamespace(tokenizer=FakeTekkenizer())
            )

    for name in (
        "mistral_common",
        "mistral_common.tokens",
        "mistral_common.tokens.tokenizers",
    ):
        mod = types.ModuleType(name)
        mod.__path__ = []
        monkeypatch.setitem(sys.modules, name, mod)
    mistral_mod = types.ModuleType("mistral_common.tokens.tokenizers.mistral")
    mistral_mod.MistralTokenizer = FakeMistralTokenizer
    monkeypatch.setitem(sys.modules, "mistral_common.tokens.tokenizers.mistral", mistral_mod)

    corpus = TokenizedCorpus.__new__(TokenizedCorpus)
    tokenizer = corpus._get_tokenizer(
        "beamster/NemoChonk-Flash-422B-A24B-Preview-Sushi-STQ-2.4bpw", str(pack)
    )

    assert isinstance(tokenizer, TekkenTokenizer)
    assert tokenizer.encode("hello") == [10, 11]
    assert tokenizer.decode([10, 11]) == "decoded"
