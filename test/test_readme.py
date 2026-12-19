"""Run every Python example in the README, so that it cannot go stale."""

import re
from pathlib import Path

import pytest

README = Path(__file__).parent.parent / "README.md"
BLOCKS = (
    re.findall(r"```python\n(.*?)```", README.read_text(), re.DOTALL)
    if README.exists()
    else []
)


@pytest.mark.skipif(not BLOCKS, reason="README.md not found")
@pytest.mark.parametrize("block", BLOCKS, ids=[f"block{i}" for i in range(len(BLOCKS))])
def test_readme_example_runs(block: str) -> None:
    exec(compile(block, "README.md", "exec"), {"__name__": "__readme__"})  # noqa: S102
