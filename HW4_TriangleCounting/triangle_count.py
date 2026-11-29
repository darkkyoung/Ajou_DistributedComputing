
import sys
from pyspark import SparkContext


# STEP 1: Input Normalization
# AI-assisted code (ChatGPT, 2026-11-29)

def parse_edge(line):
    parts = line.split()

    if len(parts) != 2:
        raise ValueError(f"Invalid edge: {line}")

    u, v = map(int, parts)

    if u < 0 or v < 0:
        raise ValueError(f"Invalid vertex ID: {line}")

    return (min(u, v), max(u, v))


def main():
    if len(sys.argv) != 3:
        print("Usage: triangle_count.py input_path P")
        sys.exit(1)

    input_path = sys.argv[1]
    P = int(sys.argv[2])

    if P <= 0:
        raise ValueError("P must be positive")

    sc = SparkContext(appName="HW4-TriangleCounting")
    sc.setLogLevel("WARN")

    try:
        raw = sc.textFile(input_path)

        edges = (
            raw
            .map(lambda line: line.strip())
            .filter(lambda line: line and not line.startswith("#"))
            .map(parse_edge)
            .filter(lambda edge: edge[0] != edge[1])
            .distinct(P)
        )

        print("PARTITIONS =", edges.getNumPartitions())
        print("NORMALIZED_EDGES =", edges.count())

    finally:
        sc.stop()


if __name__ == "__main__":
    main()
