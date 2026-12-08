"""
check_pending_classes.py

Standalone script that polls the /detection/pending endpoint directly
and prints the detection_classes returned by the admin API.
"""

import argparse
import os
import requests

TEST_PENDING_URL = os.getenv(
    "TEST_PENDING_URL",
    "http://114.143.215.196:5005/AeroMegh/idms/detection/pending",
)
PROD_PENDING_URL = os.getenv(
    "PROD_PENDING_URL",
    "https://idmsapi.aerogcs.com/AeroMegh/idms/detection/pending",
)


def main():
    parser = argparse.ArgumentParser(description="Check detection_classes from /detection/pending endpoint.")
    parser.add_argument("--env", choices=["test", "prod"], default="test", help="Target server (default: test)")
    args = parser.parse_args()

    url = PROD_PENDING_URL if args.env == "prod" else TEST_PENDING_URL
    resp = requests.get(url, timeout=30)

    if resp.status_code == 204 or not resp.text.strip():
        print(f"No pending job available on [{args.env.upper()}] ({url}).")
        return

    resp.raise_for_status()
    data = resp.json()
    tasks = data.get("tasks") or []
    if not tasks:
        print(f"No pending job available on [{args.env.upper()}] ({url}).")
        return

    task = tasks[0]
    raw_classes = task.get("detection_classes")
    if isinstance(raw_classes, str):
        classes = [raw_classes.lower().strip()] if raw_classes.strip() else None
    elif isinstance(raw_classes, list):
        classes = [str(c).lower().strip() for c in raw_classes if str(c).strip()] or None
    else:
        classes = None

    print(f"Task ID: {task.get('task_id')}")
    print(f"the classes which are given from endpoint is {classes}")


if __name__ == "__main__":
    main()
