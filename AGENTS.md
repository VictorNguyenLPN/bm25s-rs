# bm25s-rush

## Skills

| Task | Skill |
| --- | --- |
| Port, compatibility tests, and benchmarks | [bm25s-port](.agents/skills/bm25s-port/SKILL.md) and `ponytail` when available |
| Review changes | `ponytail-review` when available |
| Work with datasets or indexes on Hugging Face Hub | `hf-cli` when available |
| Write the IEEE paper and prepare the arXiv source bundle | [bm25s-report](.agents/skills/bm25s-report/SKILL.md), with the `pdf` skill for visual checks when available |

## Project conventions

- Keep one Rust crate with a shared library and a thin CLI. Prefer straightforward code, standard types, and dependencies with a concrete purpose. Keep validation and error handling at input boundaries.
- Keep the README to installation and a runnable `index` and `search` example. Use the paper as the comparison report. Record behavior changes and measured differences with enough detail to reproduce them.
