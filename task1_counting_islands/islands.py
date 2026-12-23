"""Count islands on a map using an iterative breadth-first flood fill.

An island is a group of land cells (``1``) connected horizontally or
vertically. Cells touching only diagonally are *not* connected.
"""

import argparse
import sys
from collections import deque
from collections.abc import Sequence

# Up, down, left, right. Diagonals are deliberately excluded.
_DIRECTIONS = ((-1, 0), (1, 0), (0, -1), (0, 1))


def _validate_grid(grid: object) -> None:
    """Check that ``grid`` is a rectangular list/tuple of rows of 0 or 1.

    Args:
        grid: Object to validate.

    Raises:
        TypeError: If ``grid`` or a row is not a list/tuple, or a cell is not
            an ``int`` (``bool`` is rejected too).
        ValueError: If rows differ in length or a cell is not 0 or 1.
    """
    if not isinstance(grid, list | tuple):
        raise TypeError(f"grid must be a list or tuple of rows, got {_name(grid)}")
    for r, row in enumerate(grid):
        if not isinstance(row, list | tuple):
            raise TypeError(f"row {r} must be a list or tuple, got {_name(row)}")
    expected_cols = len(grid[0]) if grid else 0
    for r, row in enumerate(grid):
        if len(row) != expected_cols:
            raise ValueError(
                f"grid must be rectangular: row {r} has {len(row)} columns, "
                f"expected {expected_cols}"
            )
        for c, cell in enumerate(row):
            if type(cell) is not int:
                raise TypeError(
                    f"cell ({r}, {c}) must be an int 0 or 1, got {_name(cell)}"
                )
            if cell not in (0, 1):
                raise ValueError(f"cell ({r}, {c}) must be 0 or 1, got {cell}")


def _name(obj: object) -> str:
    """Return the type name of ``obj`` for error messages."""
    return type(obj).__name__


def _flood_fill(
    grid: Sequence[Sequence[int]],
    visited: list[list[bool]],
    start_r: int,
    start_c: int,
) -> None:
    """Mark every cell of the island containing ``(start_r, start_c)`` visited.

    Iterative BFS over 4-neighbours. Cells are marked when queued, so each one
    enters the queue at most once.

    Args:
        grid: Validated, rectangular grid of 0/1 cells.
        visited: Visited flags with the same shape as ``grid``; updated in place.
        start_r: Row of an unvisited land cell.
        start_c: Column of that cell.
    """
    rows, cols = len(grid), len(grid[0])
    visited[start_r][start_c] = True
    queue = deque([(start_r, start_c)])
    while queue:
        r, c = queue.popleft()
        for dr, dc in _DIRECTIONS:
            nr, nc = r + dr, c + dc
            if (
                0 <= nr < rows
                and 0 <= nc < cols
                and grid[nr][nc] == 1
                and not visited[nr][nc]
            ):
                visited[nr][nc] = True
                queue.append((nr, nc))


def count_islands(grid: Sequence[Sequence[int]]) -> int:
    """Count the islands in a grid.

    Runs in O(M*N) time and uses O(M*N) extra memory for the visited flags.
    The input is not modified. In error messages cells are 0-based ``(r, c)``.

    Args:
        grid: Rectangular list or tuple of rows (each a list or tuple of
            ints); each cell is ``1`` (land) or ``0`` (ocean). An empty grid or
            empty rows have no islands. Convert NumPy arrays with ``.tolist()``.

    Returns:
        The number of 4-connected groups of land cells.

    Raises:
        TypeError: If ``grid`` or a row is not a list/tuple, or a cell is not
            an ``int``.
        ValueError: If rows differ in length or a cell is not 0 or 1.
    """
    _validate_grid(grid)
    rows = len(grid)
    cols = len(grid[0]) if rows else 0
    visited = [[False] * cols for _ in range(rows)]
    islands = 0

    for r in range(rows):
        for c in range(cols):
            if grid[r][c] == 1 and not visited[r][c]:
                islands += 1
                _flood_fill(grid, visited, r, c)
    return islands


def parse_input(text: str) -> list[list[int]]:
    """Parse the task's text format into a grid.

    Format: a header line ``M N`` followed by ``M`` rows of ``N`` values, each
    ``0`` or ``1``, separated by whitespace. Blank lines are ignored. Row and
    column numbers in error messages are 1-based (as a person would count).

    Args:
        text: Raw input text.

    Returns:
        The matrix as a list of ``M`` rows with ``N`` ints each.

    Raises:
        ValueError: If the header or the matrix does not follow the format.
    """
    lines = [line.split() for line in text.splitlines() if line.strip()]
    if not lines:
        raise ValueError("input is empty: expected a header line 'M N'")
    header = lines[0]
    if len(header) != 2:
        raise ValueError(
            f"header must contain exactly two integers 'M N', got '{' '.join(header)}'"
        )
    if not all(t.isascii() and t.isdigit() for t in header):
        raise ValueError(
            f"header must contain non-negative integers, got '{' '.join(header)}'"
        )
    m, n = int(header[0]), int(header[1])
    if m < 1 or n < 1:
        raise ValueError(f"M and N must be positive integers, got M={m}, N={n}")

    body = lines[1:]
    if len(body) != m:
        raise ValueError(f"expected {m} matrix rows, got {len(body)}")
    grid: list[list[int]] = []
    for r, tokens in enumerate(body, start=1):
        if len(tokens) != n:
            raise ValueError(f"row {r} has {len(tokens)} values, expected {n}")
        for c, token in enumerate(tokens, start=1):
            if token not in ("0", "1"):
                raise ValueError(f"row {r}, column {c}: expected 0 or 1, got '{token}'")
        grid.append([int(t) for t in tokens])
    return grid


def main(argv: list[str] | None = None) -> int:
    """Run the command-line interface.

    Reads the map from ``FILE`` or from stdin, prints the island count.

    Args:
        argv: Command-line arguments (without the program name); defaults to
            ``sys.argv[1:]``.

    Returns:
        Exit code: 0 on success, 1 on invalid or unreadable input.
    """
    parser = argparse.ArgumentParser(
        prog="task1_counting_islands",
        description="Count islands (4-connected groups of 1s) in an MxN map.",
    )
    parser.add_argument("file", nargs="?", help="input file; stdin if omitted")
    args = parser.parse_args(argv)
    try:
        if args.file:
            with open(args.file, encoding="utf-8") as handle:
                text = handle.read()
        else:
            text = sys.stdin.read()
        # count_islands re-validates: cheap, and keeps the public API safe alone.
        print(count_islands(parse_input(text)))
    except (OSError, ValueError, TypeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0
