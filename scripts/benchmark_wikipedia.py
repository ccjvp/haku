"""Compare Haku against turbopuffer's five headline Wikipedia queries at k=100.

Reference: https://turbopuffer.com/blog/fts-v2-maxscore#appendix-turbopuffer-fts-v2-benchmark-results
Run against an already indexed copy of the Quickwit Wikipedia corpus.
"""

import sys
from math import ceil
from random import Random
from statistics import median
from time import perf_counter
from urllib.parse import urlencode
from urllib.request import urlopen

SEARCH_URL = "http://localhost:3001/query"
TOP_K = 100
WARMUP_SECONDS = 60
MEASURED_PASSES = 100
TURBOPUFFER_LATENCIES_MS = {
    "san francisco": (7.5, 2.8),
    "the who": (57.3, 6.7),
    "united states constitution": (19.8, 5.1),
    "lord of the rings": (75.4, 6.3),
    "pop singer songwriter born 1989 won best country song time person of year": (174.4, 20.1),
}


def search(url):
    started_at = perf_counter()
    with urlopen(url, timeout=30) as response:
        response.read()
    return (perf_counter() - started_at) * 1000


def percentile(ordered_latencies, percent):
    return ordered_latencies[ceil(percent * len(ordered_latencies) / 100) - 1]


def main():
    urls_by_query = {
        query: f"{SEARCH_URL}?{urlencode({'q': query, 'k': TOP_K})}"
        for query in TURBOPUFFER_LATENCIES_MS
    }
    queries_in_run_order = list(urls_by_query)
    Random(2).shuffle(queries_in_run_order)
    latencies_by_query = {query: [] for query in urls_by_query}
    print(
        f"{len(urls_by_query)} queries at k={TOP_K}, one request at a time: "
        f"{WARMUP_SECONDS}s warm-up (full passes), then {MEASURED_PASSES} measured passes.",
        file=sys.stderr,
    )

    def run_pass(phase, round_number):
        for query in queries_in_run_order:
            try:
                elapsed_ms = search(urls_by_query[query])
            except OSError as error:
                raise SystemExit(
                    f"{phase} pass {round_number} failed for {query!r}, k={TOP_K}: {error}"
                ) from error
            if phase == "measurement":
                latencies_by_query[query].append(elapsed_ms)

    try:
        warmup_deadline = perf_counter() + WARMUP_SECONDS
        round_number = 1
        while True:
            run_pass("warm-up", round_number)
            if perf_counter() >= warmup_deadline:
                break
            round_number += 1
        for round_number in range(1, MEASURED_PASSES + 1):
            run_pass("measurement", round_number)
    except KeyboardInterrupt:
        raise SystemExit("\nBenchmark interrupted; no complete results.") from None

    headers = ("Query", "haku p50", "haku p90", "haku p99", "tpuf v1 ref", "tpuf v2 ref")
    rows = []
    for query, (v1_ms, v2_ms) in TURBOPUFFER_LATENCIES_MS.items():
        ordered_latencies = sorted(latencies_by_query[query])
        haku_p50_ms = median(ordered_latencies)
        haku_p90_ms = percentile(ordered_latencies, 90)
        haku_p99_ms = percentile(ordered_latencies, 99)
        rows.append((
            query, f"{haku_p50_ms:.2f}", f"{haku_p90_ms:.2f}", f"{haku_p99_ms:.2f}",
            f"{v1_ms:.1f}", f"{v2_ms:.1f}",
        ))

    column_widths = [max(map(len, column)) for column in zip(headers, *rows)]
    separators = ("-" * column_widths[0], *(
        "-" * (width - 1) + ":" for width in column_widths[1:]
    ))
    print("haku warm localhost vs. published tpuf reference")
    for query_cell, *numeric_cells in (headers, separators, *rows):
        aligned_cells = [query_cell.ljust(column_widths[0])]
        aligned_cells.extend(
            cell.rjust(width) for cell, width in zip(numeric_cells, column_widths[1:])
        )
        print("| " + " | ".join(aligned_cells) + " |")


if __name__ == "__main__":
    main()
