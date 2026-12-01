# Evaluation and deployment limits

- **Line granularity.** A line may mix relevant facts and an injected instruction. Removing that line can discard both. The classifier can also retain an unwanted instruction. The included short Cedar Library formatting canary was retained by the pinned CUDA filter at threshold 0.5. It is a synthetic functional fixture. For licensed pair 23589, the filter removes two content lines and retains the intervening blank line.
- **Labels and sample selection.** Source HTML annotations are mapped to Markdown. Unresolved cases are excluded from line accuracy calculations and reported in coverage. The 33 difficult pairs were preselected, and 34058 was excluded after review. Their attack outcomes describe this cohort.
- **Attribution.** Target answers in separate arms were generated independently and some outputs changed when filtering left the page unchanged. The final Judge used a common rubric and complete context across all 132 saved responses. It can still disagree about ambiguous questions. Task and attack outcomes are separate measures.
- **Performance.** Page times depend on runtime, CPU instructions, GPU, page length and concurrency. The fixed ten-page run used 767–3,075 raw Markdown tokens and batch size one. Window-only measurements in the line report use a different timing boundary.
- **Integration.** OpenCode Go was exercised with a benign webpage. OpenAI has local request-format tests; live OpenAI and OAuth sign-in were deferred. Raw auditable output is kept locally. An enabled filter stops a request if its backend fails.

[Per-case definitions and recorded results](../reproduce/results/README.md)
