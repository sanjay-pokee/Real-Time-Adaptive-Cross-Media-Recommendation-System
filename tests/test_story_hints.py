"""Descriptions written by a language model: what it is asked, what is kept, and stopping half-way."""

import json

import pytest

from scripts import write_story_hints as hints

LOKI = {"global_id": "show:1", "type": "show", "title": "Loki", "year": "2021", "original": "Loki", "topics": "time travel", "synopsis": "After stealing it."}


def test_the_model_is_told_what_is_known():
    assert hints.describe(LOKI) == "TV show: Loki (2021)\nAbout: time travel\nSynopsis: After stealing it."
    assert "Original title: Gisaengchung" in hints.describe({"type": "movie", "title": "Parasite", "original": "Gisaengchung"})


def test_answers_are_cleaned():
    answer = "1. Man in a green suit with horns\n\n2) \"he keeps dying in front of time police\"\n- 2) he keeps dying in front of time police\nSure!\nFast and Furious cars race\n" + "word " * 40
    assert hints.clean(answer, "Fast and Furious") == ["Man in a green suit with horns", "he keeps dying in front of time police"]
    assert hints.clean("it is a clown who eats kids", "It") == ["it is a clown who eats kids"]   # an everyday word is no title
    assert len(hints.clean("\n".join(f"{n}. line number {n} here" for n in range(1, 12)), "X")) == hints.HINTS


def test_the_exported_titles_can_be_read():
    works = list(hints.read_lines(hints.TITLES))
    assert len(works) > 10000 and len({work["global_id"] for work in works}) == len(works)
    assert all(work["type"] in hints.KINDS and work["title"] for work in works)


@pytest.fixture(scope="module")
def tiny():
    """A Qwen2 of two small random layers with a word tokenizer: it writes nonsense, by the real path."""
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast, Qwen2Config, Qwen2ForCausalLM

    words = ["<pad>", "<unk>", "<end>", *"a man in green who saves the whole world from time police".split()]
    plain = Tokenizer(models.WordLevel({word: n for n, word in enumerate(words)}, unk_token="<unk>"))
    plain.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=plain, pad_token="<pad>", unk_token="<unk>", eos_token="<end>", padding_side="left",
                                        model_input_names=["input_ids", "attention_mask"])
    tokenizer.chat_template = "{% for message in messages %}{{ message['content'] }} {% endfor %}"
    config = Qwen2Config(vocab_size=len(words), hidden_size=16, intermediate_size=16, num_hidden_layers=2, num_attention_heads=2,
                         num_key_value_heads=1, pad_token_id=0, eos_token_id=2, bos_token_id=None)
    return Qwen2ForCausalLM(config).eval(), tokenizer


def test_writing_goes_on_where_it_stopped(tiny, tmp_path):
    works = [LOKI | {"global_id": f"show:{n}"} for n in range(5)]
    out = tmp_path / "hints.jsonl"
    assert hints.write(*tiny, works[:2], out, batch_size=2, max_hours=1) == 0
    with open(out, "a", encoding="utf-8") as file:
        file.write('{"global_id": "show:2", "hi')                # the session died here
    assert hints.write(*tiny, works, out, batch_size=2, max_hours=1) == 0
    lines = list(hints.read_lines(out))
    assert [line["global_id"] for line in lines] == [f"show:{n}" for n in range(5)]
    assert all(isinstance(line["hints"], list) for line in lines)
    assert hints.write(*tiny, works, out, batch_size=2, max_hours=1) == 0 and len(list(hints.read_lines(out))) == 5


def test_time_is_up(tiny, tmp_path):
    assert hints.write(*tiny, [LOKI], tmp_path / "hints.jsonl", batch_size=2, max_hours=0) == 1


def test_a_full_gpu_halves_the_batch(tiny, tmp_path, monkeypatch):
    import torch

    sizes = []

    def answers(model, tokenizer, works):
        sizes.append(len(works))
        if len(works) > 1:
            raise torch.cuda.OutOfMemoryError("full")
        return ["a man in green saves time"] * len(works)

    monkeypatch.setattr(hints, "answers", answers)
    out = tmp_path / "hints.jsonl"
    assert hints.write(None, None, [LOKI | {"global_id": f"show:{n}"} for n in range(3)], out, batch_size=4, max_hours=1) == 0
    assert sizes == [3, 2, 1, 1, 1]
    assert [json.loads(line)["hints"] for line in open(out, encoding="utf-8")] == [["a man in green saves time"]] * 3
