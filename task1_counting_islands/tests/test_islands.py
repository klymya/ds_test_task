"""Tests for Task 1: island counting."""

import copy
import io
import random
from pathlib import Path

import pytest

from task1_counting_islands import count_islands, parse_input
from task1_counting_islands.islands import main

EXAMPLES = Path(__file__).resolve().parent.parent / "examples"

TASK_EXAMPLES = [
    ("case1.txt", [[0, 1, 0], [0, 0, 0], [0, 1, 1]], 2),
    ("case2.txt", [[0, 0, 0, 1], [0, 0, 1, 0], [0, 1, 0, 0]], 3),
    ("case3.txt", [[0, 0, 0, 1], [0, 0, 1, 1], [0, 1, 0, 1]], 2),
]


@pytest.mark.parametrize(("name", "grid", "expected"), TASK_EXAMPLES)
def test_task_examples(name: str, grid: list[list[int]], expected: int) -> None:
    """The three examples from the task, as grids and as input files."""
    assert count_islands(grid) == expected
    assert parse_input((EXAMPLES / name).read_text()) == grid


@pytest.mark.parametrize(
    ("name", "expected"), [(name, expected) for name, _, expected in TASK_EXAMPLES]
)
def test_cli_examples(
    name: str,
    expected: int,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The command line prints exactly the island count."""
    assert main([str(EXAMPLES / name)]) == 0
    assert capsys.readouterr().out == f"{expected}\n"


EDGE_CASES = [
    ("empty grid", [], 0),
    ("empty rows", [[]], 0),
    ("single water", [[0]], 0),
    ("single land", [[1]], 1),
    ("all water", [[0] * 4 for _ in range(3)], 0),
    ("all land", [[1] * 4 for _ in range(3)], 1),
    ("single row", [[1, 0, 1, 1, 0, 1]], 3),
    ("single column", [[1], [1], [0], [1]], 2),
    ("checkerboard", [[1, 0, 1], [0, 1, 0], [1, 0, 1]], 5),
    ("main diagonal", [[int(r == c) for c in range(4)] for r in range(4)], 4),
    ("anti-diagonal + pair", [[0, 0, 1], [0, 1, 1], [1, 0, 0]], 2),
    (
        "ring with inner island",
        [
            [1, 1, 1, 1, 1],
            [1, 0, 0, 0, 1],
            [1, 0, 1, 0, 1],
            [1, 0, 0, 0, 1],
            [1, 1, 1, 1, 1],
        ],
        2,
    ),
    (
        "snake",
        [[1, 1, 1, 1], [0, 0, 0, 1], [1, 1, 0, 1], [1, 0, 0, 1], [1, 1, 1, 1]],
        1,
    ),
    ("U shape", [[1, 0, 1], [1, 0, 1], [1, 1, 1]], 1),
    ("four corners", [[1, 0, 1], [0, 0, 0], [1, 0, 1]], 4),
    ("tuples", ((0, 1), (1, 0)), 2),
]


@pytest.mark.parametrize(
    ("grid", "expected"),
    [pytest.param(g, e, id=n) for n, g, e in EDGE_CASES],
)
def test_edge_cases(grid: list[list[int]], expected: int) -> None:
    """Corner cases of the algorithm."""
    assert count_islands(grid) == expected


def test_input_not_mutated() -> None:
    """count_islands must leave the caller's grid untouched."""
    grid = [[0, 1, 0], [1, 1, 0], [0, 0, 1]]
    snapshot = copy.deepcopy(grid)
    count_islands(grid)
    assert grid == snapshot


@pytest.mark.parametrize(
    ("name", "grid", "expected"),
    [
        ("all land 1000x1000", [[1] * 1000 for _ in range(1000)], 1),
        (
            "checkerboard 1000x1000",
            [[(r + c) % 2 for c in range(1000)] for r in range(1000)],
            1000 * 1000 // 2,
        ),
        ("strip 1x100000", [[1] * 100_000], 1),
    ],
)
def test_large_grids_no_recursion_error(
    name: str, grid: list[list[int]], expected: int
) -> None:
    """Large islands must not hit Python's recursion limit."""
    assert count_islands(grid) == expected


def _count_islands_union_find(grid: list[list[int]]) -> int:
    """Independent reference implementation using union-find."""
    rows, cols = len(grid), len(grid[0])
    parent = list(range(rows * cols))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for r in range(rows):
        for c in range(cols):
            if grid[r][c]:
                for nr, nc in ((r + 1, c), (r, c + 1)):
                    if nr < rows and nc < cols and grid[nr][nc]:
                        parent[find(r * cols + c)] = find(nr * cols + nc)
    return len(
        {find(r * cols + c) for r in range(rows) for c in range(cols) if grid[r][c]}
    )


def test_random_grids_match_union_find() -> None:
    """200 seeded random grids agree with the union-find reference."""
    rng = random.Random(0)
    for _ in range(200):
        rows, cols = rng.randint(1, 15), rng.randint(1, 15)
        p = rng.choice([0.2, 0.5, 0.8])
        grid = [[int(rng.random() < p) for _ in range(cols)] for _ in range(rows)]
        assert count_islands(grid) == _count_islands_union_find(grid), grid


@pytest.mark.parametrize(
    ("grid", "error", "match"),
    [
        (None, TypeError, "list or tuple of rows"),
        ("0101", TypeError, "list or tuple of rows"),
        ([[0, 1], "01"], TypeError, "row 1 must be a list or tuple"),
        ([[], [0]], ValueError, "rectangular"),
        ([[0, 1], [1]], ValueError, "rectangular"),
        ([[0, 2]], ValueError, r"cell \(0, 1\) must be 0 or 1, got 2"),
        ([[0, -1]], ValueError, "got -1"),
        ([[0, "1"]], TypeError, "got str"),
        ([[0, 1.0]], TypeError, "got float"),
        ([[True, 0]], TypeError, "got bool"),
        ([[None]], TypeError, "got NoneType"),
    ],
)
def test_count_islands_validation(
    grid: object, error: type[Exception], match: str
) -> None:
    """Invalid grids raise clear errors."""
    with pytest.raises(error, match=match):
        count_islands(grid)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("text", "match"),
    [
        ("", "input is empty"),
        ("  \n\n", "input is empty"),
        ("3 3 3\n0 0 0", "exactly two integers"),
        ("a 3\n0 0 0", "must contain non-negative integers"),
        ("1_0 1\n0", "must contain non-negative integers"),
        ("+1 1\n0", "must contain non-negative integers"),
        ("0 3\n", "positive integers, got M=0, N=3"),
        ("2 2\n0 1\n", "expected 2 matrix rows, got 1"),
        ("1 2\n0 1\n1 0\n", "expected 1 matrix rows, got 2"),
        ("2 3\n0 1 0\n0 1\n", "row 2 has 2 values, expected 3"),
        ("1 3\n0 2 0\n", "row 1, column 2: expected 0 or 1, got '2'"),
        # Header with M and N swapped relative to the matrix.
        ("4 3\n0 0 0 1\n0 0 1 0\n0 1 0 0\n", "expected 4 matrix rows, got 3"),
        ("3 4\n0 0 0\n0 0 1\n0 1 0\n", "row 1 has 3 values, expected 4"),
    ],
)
def test_parse_input_validation(text: str, match: str) -> None:
    """Malformed text is rejected with a clear message."""
    with pytest.raises(ValueError, match=match):
        parse_input(text)


@pytest.mark.parametrize(
    "text",
    [
        "\n 3 3 \n\n0  1\t0\n0 0 0\n0 1 1\n\n",
        "3 3\r\n0 1 0\r\n0 0 0\r\n0 1 1\r\n",
    ],
)
def test_parse_input_tolerates_whitespace(text: str) -> None:
    """Blank lines, extra spaces, tabs and Windows line endings are accepted."""
    assert count_islands(parse_input(text)) == 2


def test_main_stdin(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Reading from stdin works."""
    monkeypatch.setattr("sys.stdin", io.StringIO("3 3\n0 1 0\n0 0 0\n0 1 1\n"))
    assert main([]) == 0
    assert capsys.readouterr().out == "2\n"


def test_main_invalid_input(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Bad input gives exit code 1, an error on stderr and nothing on stdout."""
    monkeypatch.setattr("sys.stdin", io.StringIO("2 2\n0 1\n"))
    assert main([]) == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err.startswith("error:")


def test_main_missing_file(capsys: pytest.CaptureFixture[str]) -> None:
    """A missing file is reported as an error, without a traceback."""
    assert main(["/nonexistent/file.txt"]) == 1
    assert capsys.readouterr().err.startswith("error:")
