"""Run the V0 forecasting experiment against an immutable local archive."""

from argparse import ArgumentParser
from pathlib import Path

from .runner import run


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="normalized snapshot directory")
    parser.add_argument("design", type=Path, help="experiment JSON")
    parser.add_argument("output", type=Path, help="new run directory")
    parser.add_argument(
        "--encoder", type=Path, help="local encoder directory (defaults to archive)"
    )
    parser.add_argument("--cache", type=Path, default=Path("data/embeddings.sqlite"))
    parser.add_argument(
        "--extract-cache", type=Path, help="signal cache from qepred.extract_scoring"
    )
    parser.add_argument(
        "--final", action="store_true", help="evaluate holdout after freezing all choices"
    )
    parser.add_argument(
        "--forecast-cache",
        type=Path,
        help="precomputed language-model log-likelihoods (python -m qepred.llmscore)",
    )
    args = parser.parse_args()
    run(
        args.archive,
        args.design,
        args.output,
        encoder_path=args.encoder,
        cache=args.cache,
        final=args.final,
        forecast_cache=args.forecast_cache,
        extract_cache=args.extract_cache,
    )
    print(f"Completed {args.output} ({'including holdout' if args.final else 'development only'})")


if __name__ == "__main__":
    main()
