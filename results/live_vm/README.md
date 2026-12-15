# Live predictions from the VM (2 Nov – 15 Dec 2026)

`predictions_public.jsonl` is the VM's live log (`outputs/logs/predictions.jsonl`), copied before the VM was shut down on 15 Dec 2026. It contains all 126 submitted predictions, and the test week 9–13 Nov is 20 of them.

The fields `reference_price`, `data_source` and `reference_source` were removed. Every other field is unchanged.

The reference price can still be recovered as `price_quantiles.q50 / exp(z_quantiles.q50)`. The web app recovers it this way when it scores the log.

The VM kept an older `calendar.csv`, so it also predicted on the 7 and 10 Dec 2026 market holidays. The web history skips those 8 rows.

The project owner approved publishing this file on 15 Dec 2026.
