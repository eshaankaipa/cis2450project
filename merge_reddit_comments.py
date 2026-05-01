#!/usr/bin/env python3
import argparse
import csv
from pathlib import Path


def append_labeled_rows(
    source_path: Path,
    label: str,
    writer: csv.writer,
    expected_header: list[str] | None,
    write_header: bool = False,
) -> tuple[list[str], int]:
    with source_path.open("r", encoding="utf-8", newline="") as source_file:
        reader = csv.reader(source_file)
        header = next(reader)

        if expected_header is not None and header != expected_header:
            raise ValueError(
                f"Header mismatch in {source_path}. Expected {expected_header}, got {header}"
            )

        if write_header:
            writer.writerow(header + ["sentiment_label"])

        count = 0
        for row_index, row in enumerate(reader, start=2):
            if len(row) != len(header):
                raise ValueError(
                    f"Malformed row in {source_path} at logical row {row_index}: "
                    f"expected {len(header)} columns but got {len(row)}"
                )
            writer.writerow(row + [label])
            count += 1

        return header, count


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Combine positive and negative Reddit comments CSV files "
            "into a single labeled CSV."
        )
    )
    parser.add_argument(
        "--positive",
        default="/Users/eshaankaipa/Downloads/archive (3)/comments_positive.csv",
        help="Absolute path to comments_positive.csv",
    )
    parser.add_argument(
        "--negative",
        default="/Users/eshaankaipa/Downloads/archive (3)/comments_negative.csv",
        help="Absolute path to comments_negative.csv",
    )
    parser.add_argument(
        "--output",
        default="/Users/eshaankaipa/Downloads/cisfinalproject/reddit_comments_combined.csv",
        help="Absolute path for merged output CSV",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite output file if it already exists",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    positive_path = Path(args.positive)
    negative_path = Path(args.negative)
    output_path = Path(args.output)

    for input_path in (positive_path, negative_path):
        if not input_path.is_file():
            raise FileNotFoundError(f"Input file not found: {input_path}")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.exists() and not args.overwrite:
        raise FileExistsError(
            f"Output file already exists: {output_path}. Use --overwrite to replace it."
        )

    csv.field_size_limit(1024 * 1024 * 1024)

    with output_path.open("w", encoding="utf-8", newline="") as output_file:
        writer = csv.writer(output_file)

        header, positive_count = append_labeled_rows(
            source_path=positive_path,
            label="positive",
            writer=writer,
            expected_header=None,
            write_header=True,
        )

        _, negative_count = append_labeled_rows(
            source_path=negative_path,
            label="negative",
            writer=writer,
            expected_header=header,
            write_header=False,
        )

    total_count = positive_count + negative_count
    print(f"Output file: {output_path}")
    print(f"Positive rows written: {positive_count}")
    print(f"Negative rows written: {negative_count}")
    print(f"Total rows written: {total_count}")


if __name__ == "__main__":
    main()
