# Data and checkpoints

Nothing large is stored in git. Checkpoints and collected datasets live in a data directory outside the repository:

```text
$PAWM_DATA_DIR            (default ~/pawm-data; keep it outside iCloud/Dropbox-synced folders)
├── checkpoints/<id>/checkpoint.pt      frozen policies, read-only, hash-verified
└── datasets/<name>/                    outputs of `pawm collect --out`
```

`PAWM_DATA_DIR` is the only environment variable this project reads.

## Frozen policies

The benchmark can collect data with three SAC+HER policies trained on nominal FetchPush. They are **not included in this repository and were not copied when it was created.** Without them everything works with random actions, and the three tests that need them are skipped.

| Id | Training seed | Steps | SHA-256 (first 12) |
| --- | --- | --- | --- |
| `fetch_push_fp32_seed0` | 0 | 1,000,000 | 07f6244471f8 |
| `fetch_push_fp32_seed1` | 1 | 1,000,000 | 1f569ab405ed |
| `fetch_push_fp32_seed2` | 2 | 1,000,000 | 901ab0c01a2a |

Full hashes are in `src/pawm/base_policy/checkpoints.json`. Every load checks the file against them; a missing or different file is an error, never replaced by something else.

To install one, copy it to `$PAWM_DATA_DIR/checkpoints/<id>/checkpoint.pt` (6 MB each). They are produced by [quantrl-fetch](https://github.com/m-alan08/quantrl-fetch) as `runs/<id>/checkpoint.pt`.

## Environment seed ranges

| Range | Use |
| --- | --- |
| 1,000,000+ and 2,000,000+ | training-time evaluation and calibration of the policies |
| 3,000,000 to 4,999,999 | earlier evaluations of the policies; refused by `pawm.splits` (`RESERVED_SEED_RANGES`) |
| 7,000,000 to 7,999,999 | PAWM benchmark splits |
