# T03 RADAR Test-Time Search Trend

The issued taskbook is preserved in the conversation. Key frozen settings:

- Upstream: `yihang0410/RADAR@a259579cd1cb34c786942defd24a36004aa301a6`
- Problems: in-distribution n100 ATSP, RCVRP, RCVRPTW, 1,280 instances each
- G: official 8x augmentation and multistart greedy
- S: 8x augmentation and multistart sampling for 200 rounds
- E1/E2: official RL4CO EASEmb/EASLay, round budget scaled by measured timing
- Timing: one shared batch per problem, 20 alternating repetitions
- Checkpoints: 5%, 10%, 25%, 50%, 100%
- Seed: 0, shared batch size: 32
- Total cap: 12 single-card hours
- Deliver only script-generated `gates.json` and `RESULT.md`
