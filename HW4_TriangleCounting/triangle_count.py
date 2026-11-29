
import sys
import time
from itertools import combinations
from pyspark import SparkContext, StorageLevel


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


# STEP 6: Execution and Error Handling
# AI-assisted code (ChatGPT, 2026-11-30)

def main():
    if len(sys.argv) != 3:
        print(
            "Usage: triangle_count.py input_path P",
            file=sys.stderr
        )
        return 1

    input_path = sys.argv[1]

    try:
        P = int(sys.argv[2])

        if P <= 0:
            raise ValueError

    except ValueError:
        print(
            "[Error] P must be a positive integer.",
            file=sys.stderr
        )
        return 1

    sc = None

    try:
        sc = SparkContext(
            appName="HW4-TriangleCounting"
        )
        sc.setLogLevel("WARN")

        # Start execution time measurement

        start_time = time.perf_counter()

        # STEP 1: Edge Normalization

        raw = sc.textFile(input_path)

        edges = (
            raw
            .map(lambda line: line.strip())
            .filter(lambda line: line and not line.startswith("#"))
            .map(parse_edge)
            .filter(lambda edge: edge[0] != edge[1])
            .distinct(P)
            .persist(StorageLevel.MEMORY_AND_DISK)
        )

        normalized_edges = edges.count()

        # STEP 2: Degree Calculation
        # AI-assisted code (ChatGPT, 2026-11-29)

        degrees = (
            edges
            .flatMap(lambda edge: [
                (edge[0], 1),
                (edge[1], 1)
            ])
            .reduceByKey(lambda a, b: a + b, P)
            .persist(StorageLevel.MEMORY_AND_DISK)
        )

        # STEP 3: Forward Neighbor Construction
        # AI-assisted code (ChatGPT, 2026-11-29)

        # Join 1: Attach degree of vertex u

        edges_with_u_degree = edges.join(degrees, P)

        # Change key from u to v

        edges_by_v = edges_with_u_degree.map(
            lambda x: (x[1][0], (x[0], x[1][1]))
        )

        # Join 2: Attach degree of vertex v

        edges_with_degrees = edges_by_v.join(degrees, P)

        # Orient edges by (degree, vertex ID)

        oriented_edges = edges_with_degrees.map(
            orient_edge
        )

        # Group forward neighbors

        neighbors = (
            oriented_edges
            .groupByKey(P)
            .mapValues(list)
        )

        # STEP 4: Triangle Candidate Generation
        # AI-assisted code (ChatGPT, 2026-11-29)

        candidates = neighbors.flatMap(
            generate_candidates
        )

        candidate_counts = candidates.reduceByKey(
            lambda a, b: a + b, P
        )

        # STEP 5: Triangle Counting
        # AI-assisted code (ChatGPT, 2026-11-30)

        edge_keys = edges.map(
            lambda edge: (edge, 1)
        )

        closed_triangles = candidate_counts.join(
            edge_keys, P
        )

        triangle_count = closed_triangles.map(
            lambda x: x[1][0]
        ).sum()

        # STEP 6: Stop time measurement

        elapsed_seconds = (
            time.perf_counter() - start_time
        )

        # Report actual partition counts

        print(
            f"[Partitions] "
            f"EDGES={edges.getNumPartitions()} "
            f"DEGREES={degrees.getNumPartitions()} "
            f"JOIN_U={edges_with_u_degree.getNumPartitions()} "
            f"JOIN_V={edges_with_degrees.getNumPartitions()} "
            f"NEIGHBORS={neighbors.getNumPartitions()} "
            f"CANDIDATE_COUNTS={candidate_counts.getNumPartitions()} "
            f"FINAL_JOIN={closed_triangles.getNumPartitions()}"
        )

        # Required result format

        print(
            f"[Result] APP_ID={sc.applicationId} "
            f"INPUT={input_path} "
            f"PARTITIONS={P} "
            f"NORMALIZED_EDGES={normalized_edges} "
            f"TRIANGLES={triangle_count} "
            f"ELAPSED_SECONDS={elapsed_seconds:.6f}"
        )

        return 0

    except Exception as e:
        print(f"[Error] {e}", file=sys.stderr)
        return 1

    finally:
        if sc is not None:
            sc.stop()


if __name__ == "__main__":
    sys.exit(main())
