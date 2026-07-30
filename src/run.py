"""CLI entry point.

    python -m src.run --config configs/exp1_naive_random.yaml

One config per experiment variant; the config decides which experiment module
runs. Results, the resolved config and its hash all land under
``results/<config name>/``.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from src.config import Config, ConfigError, load_config


def dispatch(config: Config, verbose: bool = True) -> dict[str, object]:
    """Run the experiment this config names.

    Imports are local so that running one experiment does not pay the import
    cost of the others (matplotlib and torchvision between them add seconds).
    """
    if config.experiment == "supervised":
        from src.experiments.supervised import run as run_supervised

        return run_supervised(config, verbose=verbose)
    if config.experiment == "dedup_audit":
        from src.experiments.dedup_audit import run as run_dedup_audit

        return run_dedup_audit(config, verbose=verbose)
    if config.experiment == "crossdomain":
        from src.experiments.crossdomain import run as run_crossdomain

        return run_crossdomain(config, verbose=verbose)
    if config.experiment == "fieldcurve":
        from src.experiments.fieldcurve import run as run_fieldcurve

        return run_fieldcurve(config, verbose=verbose)
    if config.experiment == "gradcam":
        from src.experiments.gradcam import run as run_gradcam

        return run_gradcam(config, verbose=verbose)
    raise ConfigError(f"no runner for experiment {config.experiment!r}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m src.run", description=__doc__)
    parser.add_argument("--config", required=True, type=Path, help="path to a config YAML")
    parser.add_argument("--quiet", action="store_true", help="suppress progress output")
    args = parser.parse_args(argv)

    try:
        config = load_config(args.config)
    except ConfigError as exc:
        print(f"config error: {exc}", file=sys.stderr)
        return 2

    started = time.time()
    dispatch(config, verbose=not args.quiet)
    if not args.quiet:
        print(f"done in {time.time() - started:.1f}s -> {config.results_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
