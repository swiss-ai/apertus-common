# Release notes

Each pull request appends a concise one- or two-sentence bullet under the latest
pending version heading.

## 0.3.0 (pending)

- (#13) Inputs now enter only before the first burst or after `<|wait|>`
  (`conversation/wait`, `HistoryCheckpoint.in_burst`; `training/input-mid-burst`
  removed). `conversation/input-order` enforces
  `host -> result -> document -> user` delivery order within each input block,
  leaving within-category FIFO to harnesses and training.
