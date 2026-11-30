"""Command line interface for cleanaudio processor.

Usage:
    python -m processor.cli input.mp4 --remove instrumental,vocals
"""

import argparse
import sys
from pathlib import Path

from .config import DEFAULT_SEPARATION_MODEL
from .exceptions import NoAudioLeft, ProcessorError
from .pipeline import process_media


def make_progress_printer():
    last_stage = None
    last_pct = -1

    def progress(stage: str, percent: int):
        nonlocal last_stage, last_pct
        if stage != last_stage or percent >= last_pct + 5 or percent == 100:
            print(f"[{stage}] {percent}%", flush=True)
            last_stage = stage
            last_pct = percent

    return progress


def main() -> int:
    parser = argparse.ArgumentParser(
        prog="python -m processor.cli",
        description="Clean audio by removing instrumentals and/or singing vocals.",
    )
    parser.add_argument(
        "input",
        type=str,
        help="Path to the input media file (video or audio)",
    )
    parser.add_argument(
        "--remove",
        type=str,
        required=True,
        help="Comma-separated stems to remove: 'instrumental', 'vocals', or 'instrumental,vocals'",
    )
    parser.add_argument(
        "-o", "--output",
        type=str,
        default=None,
        help="Optional path for the cleaned output file",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=DEFAULT_SEPARATION_MODEL,
        help=f"Separation model (default: {DEFAULT_SEPARATION_MODEL})",
    )

    args = parser.parse_args()

    input_path = Path(args.input)
    if not input_path.exists():
        sys.stderr.write(f"Error: input file does not exist: {input_path}\n")
        return 1

    try:
        progress_fn = make_progress_printer()
        output_file = process_media(
            input_path=input_path,
            remove_options=args.remove,
            output_path=args.output,
            separation_model=args.model,
            progress_callback=progress_fn,
        )
        print(f"Success: Processed media saved to {output_file}")
        return 0
    except NoAudioLeft as e:
        sys.stderr.write(f"NoAudioLeft Error: {e}\n")
        return 2
    except ProcessorError as e:
        sys.stderr.write(f"Processor Error: {e}\n")
        return 1
    except Exception as e:
        sys.stderr.write(f"Unexpected Error: {e}\n")
        return 1


if __name__ == "__main__":
    sys.exit(main())
