"""Command-line entry for the PA2Perturb node-level pipeline."""

import argparse
import logging
from datetime import datetime
from pathlib import Path

from pipeline import add_arguments, run_pipeline


def main():
    parser = argparse.ArgumentParser(description="PA2Perturb node verification")
    add_arguments(parser)
    args = parser.parse_args()
    if args.method != 'ours' or args.task != 'node':
        parser.error('Use experiment.py for other methods and task levels')
    Path('logs').mkdir(exist_ok=True)
    path = Path('logs') / f"pa2perturb_{datetime.now():%Y%m%d_%H%M%S}.log"
    logging.basicConfig(level=logging.INFO, handlers=[logging.FileHandler(path), logging.StreamHandler()])
    result = run_pipeline(args)
    print(f"VSR {result['vsr']:.2%} | FPR {result['fpr']:.2%} | "
          f"CAR {result['car']:.2%} | Clean CAR {result['clean_car']:.2%}")
    if 'illegal' in result:
        print(result['illegal'])
        for record in result['clean']:
            print(record)


if __name__ == '__main__':
    main()
