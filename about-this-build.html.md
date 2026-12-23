# About this build

This documentation was built on **2026-12-23 21:11 UTC** from commit 0d26fb2 on branch main, for **atonal 0.0.9** (from pyproject.toml).

#### NOTE
Nothing suggests a mismatch: the tree was clean at the commit above, and the documented version is the one on PyPI.

## Source

|                     |                                          |
|---------------------|------------------------------------------|
| Commit              | 0d26fb245bbf84156781c332a07dd8e4416c8e7b |
| Branch              | main                                     |
| Tags at this commit | 0.0.9                                    |
| Working tree        | clean                                    |
| Remote              | https://github.com/thorwhalen/atonal     |

## Continuous integration

|              |                                                                               |
|--------------|-------------------------------------------------------------------------------|
| Repository   | thorwhalen/atonal                                                             |
| Run          | 51438695501                                                                   |
| Ref          | refs/heads/main                                                               |
| Event commit | eb8c14a294e1f0928b6feef8d9ff8d1b927b9826 (in the history of the built commit) |

## Tools

|          |         |
|----------|---------|
| epythet  | 0.2.32  |
| Sphinx   | 9.1.1   |
| docutils | 0.22.4  |
| Python   | 3.12.16 |

## Configuration as resolved

|               |                             |
|---------------|-----------------------------|
| theme         | auto (Sphinx theme shibuya) |
| accent        | #3353a0                     |
| api_generator | autosummary                 |
| ignore        | tests/, scrap/, examples/   |
| agent_outputs | true                        |
| aggregates    | md                          |
| ai_artifacts  | true                        |

## Package on PyPI

Latest release: 0.0.9, the same as the documented version.

## Reproduce

```bash
git clone https://github.com/thorwhalen/atonal && cd atonal
git checkout 0d26fb245bbf84156781c332a07dd8e4416c8e7b
pip install "epythet==0.2.32"
epythet quickstart . --ignore tests/ scrap/ examples/
```

The same data, for machines: build_info.json (schema version 1).
