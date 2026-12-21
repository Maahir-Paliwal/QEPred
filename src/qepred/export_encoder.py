"""Export the approved text models to the local ONNX encoder layout that `encoding` reads.

Run once, with export-only libraries that are not project dependencies:

    uv run --locked --extra encoder --with torch --with transformers \
        python -m qepred.export_encoder data/models/hf/chrono... data/models/hf/finbert... \
        data/models/encoder-v0

Each input is a downloaded Hugging Face snapshot at a pinned commit. The output holds
`embedding/` (ChronoBERT last hidden state, mean pooled over the attention mask by `encoding.Encoder`) and
`sentiment/` (FinBERT logits), each with `model.onnx` and `tokenizer.json`, plus
`encoder.json`. The export checks ONNX against PyTorch on sample headlines.
"""

import json
from argparse import ArgumentParser
from datetime import datetime
from importlib import import_module
from pathlib import Path
from typing import Any

import numpy as np

from .encoding import EncoderInfo, ModelInfo
from .timing import ET

CHRONOBERT = "manelalab/chrono-bert-v1-20171231"
FINBERT = "ProsusAI/finbert"
SAMPLES = (
    "Acme Corp. Reports Record Fourth Quarter Revenue and Raises Full-Year Outlook",
    "8-K: Departure, Election or Compensation of Directors or Officers",
    "Company cuts guidance as demand weakens and margins fall",
)


def export(model: Any, tokenizer: Any, folder: Path, output: str) -> None:
    torch = import_module("torch")
    folder.mkdir(parents=True, exist_ok=False)
    tokenizer.backend_tokenizer.save(str(folder / "tokenizer.json"))
    sample = tokenizer(list(SAMPLES[:1]), return_tensors="pt")
    names = ["input_ids", "attention_mask"]
    if "token_type_ids" in sample and model.config.model_type == "bert":
        names.append("token_type_ids")
    axes = {n: {0: "batch", 1: "tokens"} for n in names}
    axes[output] = {0: "batch", 1: "tokens"} if output == "last_hidden_state" else {0: "batch"}

    class Wrapped(torch.nn.Module):  # type: ignore[misc,name-defined]
        def __init__(self) -> None:
            super().__init__()
            self.inner = model

        def forward(self, *args: Any) -> Any:
            return getattr(self.inner(**dict(zip(names, args, strict=True))), output)

    torch.onnx.export(
        Wrapped().eval(),
        tuple(sample[n] for n in names),
        str(folder / "model.onnx"),
        input_names=names,
        output_names=[output],
        dynamic_axes=axes,
        opset_version=17,
        dynamo=False,
    )


def check(model: Any, tokenizer: Any, folder: Path, output: str) -> float:
    """Largest absolute difference between ONNX inference and PyTorch on the samples."""
    torch = import_module("torch")
    from .encoding import Network

    network = Network(folder)
    worst = 0.0
    for text in SAMPLES:
        tokens = tokenizer(text, return_tensors="pt", truncation=True, max_length=256)
        with torch.no_grad():
            expected = getattr(model(**tokens), output)[0].numpy()
        actual = network.predict(text)
        if actual.shape != expected.shape:
            raise ValueError(f"{folder}: shape {actual.shape} != {expected.shape}")
        worst = max(worst, float(np.abs(actual - expected).max()))
    return worst


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("chronobert", type=Path, help="snapshot of " + CHRONOBERT)
    parser.add_argument("finbert", type=Path, help="snapshot of " + FINBERT)
    parser.add_argument("output", type=Path, help="new encoder directory")
    parser.add_argument("--chronobert-revision", required=True)
    parser.add_argument("--finbert-revision", required=True)
    args = parser.parse_args()
    transformers = import_module("transformers")
    config = json.loads((args.finbert / "config.json").read_text())
    labels = {v: int(k) for k, v in config["id2label"].items()}
    info = EncoderInfo(
        embedding=ModelInfo(
            model=CHRONOBERT,
            revision=args.chronobert_revision,
            license="MIT",
            training_data_end=datetime(2017, 12, 31, 23, 59, 59, tzinfo=ET),
            released_at=None,
        ),
        sentiment=ModelInfo(
            model=FINBERT,
            revision=args.finbert_revision,
            license="CC-BY-NC-SA-4.0",
            training_data_end=datetime(2018, 10, 11, 23, 59, 59, tzinfo=ET),
            released_at=None,
        ),
        dimensions=json.loads((args.chronobert / "config.json").read_text())["hidden_size"],
        positive_index=labels["positive"],
        negative_index=labels["negative"],
        duplicate_threshold=None,  # §14: uncalibrated
    )
    args.output.mkdir(parents=True, exist_ok=False)
    jobs = (
        (
            "embedding",
            transformers.AutoModel.from_pretrained(args.chronobert, attn_implementation="eager"),
            transformers.AutoTokenizer.from_pretrained(args.chronobert),
            "last_hidden_state",
        ),
        (
            "sentiment",
            transformers.AutoModelForSequenceClassification.from_pretrained(args.finbert),
            transformers.AutoTokenizer.from_pretrained(args.finbert, use_fast=True),
            "logits",
        ),
    )
    for name, model, tokenizer, output in jobs:
        model.eval()
        export(model, tokenizer, args.output / name, output)
        print(name, "max |onnx - torch| =", check(model, tokenizer, args.output / name, output))
    (args.output / "encoder.json").write_text(info.model_dump_json(indent=2) + "\n")
    print(info.model_dump_json(indent=2))


if __name__ == "__main__":
    main()
