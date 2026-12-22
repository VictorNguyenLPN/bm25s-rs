---
name: bm25s-report
description: Write or revise the bm25s-rush comparison as an IEEE LaTeX paper and prepare its arXiv source bundle. Use verified compatibility tests and retrieval benchmarks.
---

# Write the BM25S comparison report

- Start from the test outputs, benchmark files, and exact revisions. For each observed difference, give the case or metric, the Python and Rust results, the delta with units where applicable, and the practical effect. Mark unmeasured comparisons as pending in drafts. State the contribution as the Rust implementation and its comparative evaluation. Attribute BM25S to the upstream work and scope performance claims to the tested corpus, backend, and setup.
- For a new paper, copy the [IEEEtran conference template](assets/report.tex) to the report destination. Follow the specific IEEE venue template when one is supplied. Put the Abstract and Index Terms before the Introduction. Keep Related Work brief and use Implementation for design choices that affect the port. Cite original sources and verify their metadata.
- In Experiments, record the versions and backend, Rust revision and build profile, machine and thread count, dataset split, tokenizer and BM25 configuration, warm-up and run count, and the commands and raw results. Link to the exact code revision and available benchmark artifacts. Use Results and Analysis for the observed differences and their impact. Draw the Conclusion from those findings.
- Build with `latexmk -pdf -interaction=nonstopmode -halt-on-error report.tex` from its directory with `IEEEtran` installed. Check the log for unresolved citations and layout warnings. Render and inspect every page for readable tables and correct symbols. Leave temporary build files outside the source tree when verifying the template.
- For arXiv preparation, follow the [submission checklist](references/arxiv.md) after the paper and its evidence are complete.
