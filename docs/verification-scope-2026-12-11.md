# Verification scope — 11 December 2026

Status: technical documentation update; the previously published v2.0.0 code and frozen protocols remain unchanged. The author-provided Zenodo publication confirmation records v2.1.0 (11 December 2026), DOI 10.5281/zenodo.25090534. Direct record retrieval and deposited-file checksum comparison remain pending; this is a related evidence release, not a new GitHub software tag. See the [Research assistance disclosure](../DISCLOSURE.md) for the scope of automated checks; independent human validation remains outstanding.

| Evidence | Verified scope |
| --- | --- |
| Nominal inventory | 4,800 trajectories, 48,000 states, 13,440,000 recorded FE; 4,080 NPZ trajectories and 720 historical ledger trajectories |
| Conditional noise | 180 blocks, 6,480 paired forks, 12,960 arms, 51,840 checkpoint populations; exact immediate-admission counts 4,051 lower / 2,372 equal / 57 higher |
| Noise IGD | All 51,840 stored checkpoint IGD values reproduced from reconstructed references (max absolute discrepancy 4.44e-16) |
| Nominal IGD | 42,204 of 48,000 state values checked at point level; 5,796 lack complete historical population vectors |
| Historical recovery | 1,404 of 7,200 historical states recovered from archived parent vectors (156 partially recovered trajectories); no full original trajectory or original reference-file recovery |
| Paired significance | 280 nominal/external tests reproduced; zero significant direct comparisons out of 40 and zero significant noise endpoint comparisons out of 48 |

### Limits

- FE reconciliation is based on stored accounting, not a count from rerunning all optimizers. Stored historical ledgers are not complete decision-vector data.
- 174 of 1,620 historical transition anchors have mismatching hashes. Conditional forks share the paired pool; the reconstructed pools are not claimed to replay the original trajectories exactly.
- Six historical reference sets were reconstructed mathematically. Their numerical agreement does not establish identity of the missing original arrays.
- The PPS configurations jointly change mating and survival; neither single-operator causality nor original-author implementation fidelity is established. Exact pinned upstream bytes remain an open check.
- Nonsignificance is not evidence of equivalence. The public CLI supports code-only validation/smoke stages, not reproduction of the full raw campaign without separate inputs.
- Full archive data, internal documents and review materials are not included. The repository's existing tags are preserved.

The underlying frozen raw archive has SHA-256 `65fe47b3cc7eb2857e47780509031c8fd469fc616687cdf13aa89e66d3fb4531` and size 324,874,544 bytes. This identifies the input used for the checks; it does not imply public availability.
