# Task 1 — Counting Islands

Count the islands on an `M x N` map. On the map, `1` is land and `0` is ocean.

## Problem and connectivity rule

An island is a group of `1` cells that touch **horizontally or vertically**. Cells that touch only diagonally are **not** connected.

The examples in the task make this rule necessary. In example 2, the land cells `(0,3)`, `(1,2)` and `(2,1)` touch only diagonally, and the expected answer is `3`. If diagonal cells were connected, the answer would be `1`.

## Algorithm: iterative BFS flood fill

1. Scan the grid row by row.
2. Find a land cell that is not visited. This cell is part of a new island, so add 1 to the counter.
3. Flood-fill that island with breadth-first search (BFS):
   1. Put the cell in a queue and mark it as visited.
   2. Take a cell from the queue.
   3. Add its land neighbours (up, down, left, right) that are not visited to the queue. Mark each neighbour when you add it.
   4. Do steps 2 and 3 again until the queue is empty.
4. When the queue is empty, all cells of the island are marked. Thus the scan does not count the island again.
5. At the end, the counter gives the number of islands.

**Complexity:** O(M·N) time and O(M·N) extra memory for the visited flags. This time is optimal, because the algorithm must read each cell at least one time to know the answer.

### Why this algorithm

| Option | Why not / why |
|--------|---------------|
| **Iterative BFS (used)** | Linear time, short code, easy to explain. It does not depend on the recursion depth. |
| Recursive DFS | Same complexity. But Python's recursion limit (about 1000) causes a crash on large islands, for example a 100x100 map of land. |
| Union-Find | Same speed in practice, but more code. It is good when cells change and the count must change with them. This task does not need that. The tests use it only as an independent check. |
| `scipy.ndimage.label` | It hides the algorithm and adds a large dependency. |

Other design decisions:

- The algorithm does **not change** the input grid. A separate structure holds the visited cells.
- The queue is a `collections.deque`. Thus it takes a cell from the front in O(1).
- The solution uses only the standard library.

## Structure

```text
task1_counting_islands/
├── __init__.py        # exports count_islands and parse_input
├── __main__.py        # lets you run: python -m task1_counting_islands
├── islands.py         # algorithm, input parsing, validation, command-line entry point
├── examples/          # the three task examples as input files
│   ├── case1.txt
│   ├── case2.txt
│   └── case3.txt
├── tests/
│   ├── __init__.py
│   └── test_islands.py
└── README.md
```

## Input format

```text
M N
row 1
...
row M
```

`M` and `N` are positive integers. Each row has `N` values, and each value is `0` or `1`. Whitespace separates the values. The parser ignores blank lines. If the input is not correct, the parser stops with a clear message, for example `row 2 has 3 values, expected 4`.

## How to run

Run these commands from the repository root, after `uv sync` (see the root README):

```bash
# from a file
uv run python -m task1_counting_islands task1_counting_islands/examples/case2.txt   # prints 3

# from standard input
printf '3 3\n0 1 0\n0 0 0\n0 1 1\n' | uv run python -m task1_counting_islands       # prints 2
```

If the input is not valid, the program writes `error: <message>` to stderr and stops with exit code 1.

From Python, give a list or tuple of rows. To use a NumPy array, convert it with `.tolist()`:

```python
from task1_counting_islands import count_islands

count_islands([[0, 1, 0], [0, 0, 0], [0, 1, 1]])  # 2
```

## How to run the tests

Run these commands from the repository root:

```bash
uv run pytest task1_counting_islands -q      # this task only
uv run pytest -q                              # all tests in the repository
```

The tests check these items:

- the three examples from the task, as grids and as input files through the command line;
- edge cases: empty grid, 1x1, one row or one column, all land, all ocean, a checkerboard, a ring with an island in it, a snake;
- large inputs (1000x1000 and a 1x100,000 strip). These inputs cause a crash in a recursive solution;
- 200 random grids with a fixed seed, compared with an independent Union-Find implementation;
- input validation errors for the Python function and for the text parser;
- the command-line behaviour for valid and invalid input.

Code quality checks:

```bash
uv run ruff format --check .
uv run ruff check .
uv run mypy task1_counting_islands
```
