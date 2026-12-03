"""Download Wikipedia articles from Hugging Face into newline-delimited JSON."""

import argparse
import json
from pathlib import Path

import pyarrow.parquet as parquet
from huggingface_hub import HfFileSystem
from huggingface_hub.errors import HfHubHTTPError


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", default="20231101.en",
        help="Wikipedia snapshot/language, e.g. 20231101.en",
    )
    parser.add_argument("--output", type=Path, default=Path("wikipedia.jsonl"))
    parser.add_argument("--limit", type=int, help="maximum number of articles to save")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be at least 1")

    filesystem = HfFileSystem()
    count = 0
    try:
        shards = sorted(filesystem.glob(
            f"datasets/wikimedia/wikipedia/{args.config}/train-*.parquet"
        ))
        if not shards:
            raise SystemExit(f"No Wikipedia training shards found for {args.config}")

        args.output.parent.mkdir(parents=True, exist_ok=True)
        batch_size = 1000 if args.limit is None else min(1000, args.limit)
        with args.output.open("w", encoding="utf-8") as output:
            for shard in shards:
                with filesystem.open(shard, "rb") as source:
                    with parquet.ParquetFile(source) as articles:
                        for batch in articles.iter_batches(
                            batch_size=batch_size, columns=["id", "title", "text"]
                        ):
                            if args.limit is not None:
                                batch = batch.slice(0, args.limit - count)
                            for article in batch.to_pylist():
                                article["id"] = str(article["id"])
                                output.write(json.dumps(article, ensure_ascii=False) + "\n")
                            count += batch.num_rows
                            print(f"Saved {count:,} articles to {args.output}", flush=True)
                            if count == args.limit:
                                return
    except (OSError, HfHubHTTPError) as error:
        raise SystemExit(f"Download failed after {count:,} articles: {error}") from error


if __name__ == "__main__":
    main()
