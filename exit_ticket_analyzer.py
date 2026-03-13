from __future__ import annotations

import os
import subprocess
import sys


def main() -> None:
    if len(sys.argv) != 3:
        print("Usage: python exit_ticket_analyzer.py responses.csv config.json")
        sys.exit(1)

    csv_path = sys.argv[1]
    config_path = sys.argv[2]

    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"CSV file not found: {csv_path}")
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Config file not found: {config_path}")

    cmd = [
        sys.executable,
        "-m",
        "streamlit",
        "run",
        "dashboard.py",
        "--",
        csv_path,
        config_path,
    ]
    subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
