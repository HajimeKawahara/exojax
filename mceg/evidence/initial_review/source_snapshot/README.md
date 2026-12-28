# Initial review source retention

The two historical Python snapshots are retained at ExoJAX commit
[`b3e1dc822b4be28f9189910305ae4bb91c666349`](https://github.com/HajimeKawahara/exojax/tree/b3e1dc822b4be28f9189910305ae4bb91c666349).
Their bytes match both the former copies in this directory and the SHA-256
values in the unchanged initial receipts. Python copies are removed from the
record directory to follow the MCEG layout policy.

Historical Subject and Evidence references retain their original
`mceg/evidence/initial_review/source_snapshot/` prefix. The optional checks in
`tests/mceg_metadata/test_records.py` restore each original path below from that
commit into the historical reference path in a temporary inspection root. They
then use native source and artifact hash checks without executing the snapshots.
The recorded `mceg/requirements.txt` is also restored from this commit; updating
the current inspection environment does not rewrite the historical environment.
Full Git history is required. For example, inspect the retained implementation:

```sh
git show b3e1dc822b4be28f9189910305ae4bb91c666349:src/exojax/signal/convolve.py
```

This storage migration leaves contracts, templates, receipts, hashes, IDs,
outcomes and judgments unchanged. It adds no execution or scientific assessment.
The separately recorded odd-length fix remains in `../../odd_length_fix/`.

| Original path | SHA-256 |
| --- | --- |
| `src/exojax/signal/convolve.py` | `d217c75401a2bf53a6bfa0e5a3ee6c2efe2d2b59addc50da3c49de5efb8c6a10` |
| `tests/model_contracts/test_core_models.py` | `219266d8de527ccde71554b36e3f3404dda72a415c07e7fedc7c780d0a4dd216` |
