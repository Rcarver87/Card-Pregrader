import json
import os

DIR = os.path.expanduser("~/Library/Application Support/Card Pregrader")
PATH = os.path.join(DIR, "settings.json")


def load():
    try:
        with open(PATH) as fh:
            return json.load(fh)
    except Exception:
        return {}


def save(s):
    os.makedirs(DIR, exist_ok=True)
    tmp = PATH + ".tmp"
    with open(tmp, "w") as fh:
        json.dump(s, fh, indent=1)
    os.replace(tmp, PATH)


def configured(s):
    return bool(s.get("next_to_scan") or (s.get("output_dir")))
