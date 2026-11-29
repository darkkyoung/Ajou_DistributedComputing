
import sys
from itertools import combinations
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


# STEP 3: Edge Orientation
# AI-assisted code (ChatGPT, 2026-11-29)

def orient_edge(record):
    v, ((u, degree_u), degree_v) = record

    if (degree_u, u) < (degree_v, v):
        return (u, v)

    return (v, u)


# STEP 4: Triangle Candidate Generation
# AI-assisted code (ChatGPT, 2026-11-29)

def generate_candidates(record):
    u, ns = record

    for v, w in combinations(ns, 2):
        yield ((min(v, w), max(v, w)), 1)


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
        # STEP 1: Edge Normalization

        raw = sc.textFile(input_path)

        edges = (
            raw
            .map(lambda line: line.strip())
            .filter(lambda line: line and not line.startswith("#"))
            .map(parse_edge)
            .filter(lambda edge: edge[0] != edge[1])
            .distinct(P)
            .persist()
        )

        print("PARTITIONS =", edges.getNumPartitions())
        print("NORMALIZED_EDGES =", edges.count())

        # STEP 2: Degree Calculation
        # AI-assisted code (ChatGPT, 2026-11-29)

        degrees = (
            edges
            .flatMap(lambda edge: [
                (edge[0], 1),
                (edge[1], 1)
            ])
            .reduceByKey(lambda a, b: a + b, P)
            .persist()
        )

        print("DEGREE_PARTITIONS =", degrees.getNumPartitions())
        print("DEGREES =", sorted(degrees.take(10)))

        # STEP 3: Forward Neighbor Construction
        # AI-assisted code (ChatGPT, 2026-11-29)

        # Join 1
        edges_with_u_degree = edges.join(degrees, P)

        # Change key from u to v
        edges_by_v = edges_with_u_degree.map(
            lambda x: (x[1][0], (x[0], x[1][1]))
        )

        # Join 2
        edges_with_degrees = edges_by_v.join(degrees, P)

        # Edge orientation
        oriented_edges = edges_with_degrees.map(orient_edge)

        # Forward neighbors
        neighbors = (
            oriented_edges
            .groupByKey(P)
            .mapValues(list)
        )

        print("ORIENTED_EDGES =", sorted(oriented_edges.take(10)))

        print("FORWARD_NEIGHBORS =", sorted(
            (u, sorted(ns)) for u, ns in neighbors.take(10)
        ))

        # STEP 4: Triangle Candidate Generation
        # AI-assisted code (ChatGPT, 2026-11-29)

        candidates = neighbors.flatMap(generate_candidates)

        candidate_counts = candidates.reduceByKey(
            lambda a, b: a + b, P
        )

        print("CANDIDATES =", sorted(candidates.take(10)))

        print("CANDIDATE_PARTITIONS =",
              candidate_counts.getNumPartitions())

        print("CANDIDATE_COUNTS =",
              sorted(candidate_counts.take(10)))

        # STEP 5: Triangle Counting
        # AI-assisted code (ChatGPT, 2026-11-30)

        edge_keys = edges.map(lambda edge: (edge, 1))

        closed_triangles = candidate_counts.join(edge_keys, P)

        triangle_count = closed_triangles.map(
            lambda x: x[1][0]
        ).sum()

        print("EDGE_KEYS =", sorted(edge_keys.take(10)))

        print("CLOSED_TRIANGLES =",
              sorted(closed_triangles.take(10)))

        print("JOIN_PARTITIONS =",
              closed_triangles.getNumPartitions())

        print("TRIANGLES =", triangle_count)

    finally:
        sc.stop()


if __name__ == "__main__":
    main()