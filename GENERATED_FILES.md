# Inputs and generated files

Copied CSV/JSON records are frozen analysis inputs, not regenerated training outputs. SOURCE_FILE_INDEX.csv records original and sanitized hashes. Public per-run metadata may use placeholder archive references where weights/predictions are intentionally absent.

jnsm/reproduce.py writes only to the specified output folder: CONFIRMATORY_RECOMPUTED.csv, resource/fixed summaries, four PDF/SVG/PNG sets and REPRODUCTION_CHECK.json. These generated images are not bundled here. Historical analyzers may require raw run artifacts and may write into their supplied output directory; use separate working copies.

SHA256SUMS.json lists every package file except itself; VERIFY_PACKAGE.json records actual checks and deliberately distinguishes imports/CSV tests from full training/rebuild.
