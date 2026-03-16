"""CLI entry point for AgentChaos."""

from __future__ import annotations

import asyncio
import logging
import sys

import click

from agentchaos.config import load_config
from agentchaos.pipeline import get_stats, run_pipeline


def _setup_logging(verbose: bool) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )


@click.group()
def cli():
    """AgentChaos — failure-recovery dataset generator for AI agent training."""
    pass


@cli.command()
@click.option("--config", "config_path", default="config.yaml", help="Path to config file")
@click.option("--stage", default=None, type=click.Choice(["generate", "simulate", "judge", "dedup"]),
              help="Run a specific pipeline stage (default: all)")
@click.option("-v", "--verbose", is_flag=True, help="Enable debug logging")
def run(config_path: str, stage: str | None, verbose: bool):
    """Run the dataset generation pipeline."""
    _setup_logging(verbose)
    config = load_config(config_path)

    if not config.openai_api_key:
        click.echo("Warning: OPENAI_API_KEY not set. LLM calls will fail.", err=True)

    asyncio.run(run_pipeline(config, stage=stage))


@cli.command()
@click.option("--config", "config_path", default="config.yaml", help="Path to config file")
def stats(config_path: str):
    """Show counts at each pipeline stage."""
    config = load_config(config_path)
    stage_stats = get_stats(config)

    click.echo("\n  AgentChaos Pipeline Stats")
    click.echo("  " + "=" * 40)
    for stage_name, (n_shards, n_records) in stage_stats.items():
        click.echo(f"  {stage_name:15s}  {n_records:>8,} records  ({n_shards} shards)")
    click.echo()


if __name__ == "__main__":
    cli()
