# Next Actions

Current allowed action: execute T05A and T05B only.

T05A requires the owner to register the existing GPG public key with GitHub.
T05B uses existing T04 per-instance costs and requires no GPU.

The resume bundle and bootstrap command are documented in
`docs/T05_RESUME.md`. T05B has been smoke-tested locally on the three complete
OOD tasks; all three paired confidence intervals exclude zero.

Before any GPU work:

- verify the release metadata and commit verification state;
- generate paired confidence intervals for the completed OOD comparisons;
- confirm that T04 result files and release bytes remain unchanged.

Do not run the T05C reproducibility screen until T05A and T05B are complete.
