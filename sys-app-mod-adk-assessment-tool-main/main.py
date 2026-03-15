import argparse
import asyncio
import json
import sys
from orchestrator.runner import run_workflow
from tools.cache_utils import clear_cache_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="ADK Assessment Tool Pilot")
    parser.add_argument("--repo", help="Git repository URL")
    parser.add_argument("--phases", help="Comma-separated phases to run (e.g., 'ingestion,security,quality,migration,remediation,scoping')", default=None)
    parser.add_argument("--remediation", action="store_true", help="Run remediation phase at the end of the workflow (disabled by default)")
    parser.add_argument("--migration-rules", help="Path to migration assessment rules JSON", default=None)
    parser.add_argument("--migration-type", help="Migration type name (e.g., 'monolith_to_cloud', 'sdlc_readiness')", default=None)
    parser.add_argument("--clear-cache", action="store_true", help="Clear cached remediation lookups before running")
    args = parser.parse_args()

    # Require --repo for normal workflow
    if not args.repo:
        parser.error("--repo is required for workflow execution")

    if args.migration_rules:
        import os
        os.environ["MIGRATION_RULES_PATH"] = args.migration_rules
    elif args.migration_type:
        import os
        from pathlib import Path
        migrations_dir = Path(__file__).parent / "inputs" / "migrations"
        rules_file = migrations_dir / f"{args.migration_type}.json"
        if rules_file.exists():
            os.environ["MIGRATION_RULES_PATH"] = str(rules_file)
        else:
            print(f"Error: Migration type '{args.migration_type}' not found in inputs/migrations/")
            sys.exit(1)

    if args.clear_cache:
        clear_cache_dir()

    # Determine phases string: if user provided explicit --phases, respect it.
    # Otherwise use the default phases (without remediation) and append remediation
    # at the end only when --remediation is set.
    if args.phases:
        phases = args.phases
    else:
        default_phases = "ingestion,security,quality,migration,scoping"
        phases = default_phases + (",remediation" if args.remediation else "")

    asyncio.run(run_workflow(repo_url=args.repo, phases=phases))

if __name__ == "__main__":
    main()
