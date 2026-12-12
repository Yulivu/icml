# RADAR T03

Independent trend probe for test-time Efficient Active Search (EAS) on the
RADAR RRNCO checkpoints. The pinned upstream code is
`yihang0410/RADAR@a259579cd1cb34c786942defd24a36004aa301a6`.

The experiment compares official multistart greedy (`G`), multistart sampling
(`S`), EAS embedding adaptation (`E1`), and EAS layer adaptation (`E2`) with a
shared 12 single-card-hour cap. Upstream files under `vendor/RADAR/` are not
modified.
