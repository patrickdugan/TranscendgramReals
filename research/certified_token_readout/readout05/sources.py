"""Optional online verification of table provenance."""

import csv
import json
from pathlib import Path
from urllib.request import urlopen

URL = "https://raw.githubusercontent.com/vega/vega-datasets/360675726da45d8f416ba57ffff2c0cec05c5e4b/"


def main():
    specs = json.load(urlopen(URL + "datapackage.json", timeout=30))["resources"]
    for p in json.loads(Path(__file__).with_name("cases.json").read_text())[:14]:
        source = p["source"]
        entry = next(r for r in specs if r["name"] == p["name"])
        assert source == entry["path"]
        assert p["licenses"] == [q["name"] for q in entry["licenses"]]
        data = urlopen(URL + "data/" + source, timeout=30).read()
        if source.endswith(".json"):
            rows = json.loads(data)
        else:
            rows = list(
                csv.DictReader(
                    data.decode().splitlines(),
                    delimiter="\t" if source.endswith(".tsv") else ",",
                )
            )
        fields = p["fields"]
        table = [fields] + [[str(rows[i][k]) for k in fields] for i in p["indices"]]
        assert p["user"].split("\n\n")[1] == "\n".join(
            p["sep"].join(row) for row in table
        )
        print(source, p["licenses"], "OK")


if __name__ == "__main__":
    main()
