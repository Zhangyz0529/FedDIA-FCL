# FedDIA — JNSM source preparation

Adaptation and replay in federated continual intrusion detection under communication and memory constraints.

This local bundle collects the available method/data-construction sources, baseline adaptations, historical execution mappings, configs and compact evidence. It has NOT been pushed to GitHub and is not asserted to be the final BE manuscript package.

## Quick checks
```bash
python -m pip install -r jnsm/requirements-analysis.txt
python verification/verify_package.py
python jnsm/reproduce.py --output /tmp/feddia-jnsm-analysis
python scripts/train/reproduce_one.py --help
python scripts/prepare_data/rebuild_data.py --stage cic-partitions --check-imports
```
The last import check needs dpkt and other recorded preprocessing dependencies. Training needs PyTorch/CUDA plus frozen data; the analysis environment is not the historical training environment.

## Cohorts
Original93 selected runs (CIC75/USTC18),64 validation candidates (27 schedules+37 parameters),17 training winners and18 total selection checks;1674 alarm operating points. C03 has306 runs and98 contrasts (23/20/55). Resource sensitivity has120 executions (15 Task1 prefixes+105 continuations). Equal exposure has40 configurations (30 new continuations+10 reused),74700 replay presentations each. Posthoc8-seed subsets are separate.

## Layout
snapshots/: model, training and adapted baseline sources. data_preparation/: traced paired-input reconstruction. scripts/: portable entries and archived plotting. configs/: recorded settings. results/original_93/: main result/threshold CSVs. jnsm/: confirmatory, sensitivity, exposure, controls, measurements and compact plotting data. metadata/: historical/public version binding. verification/: package and data identity checks.

Read LICENSING_STATUS.md, third_party/README.md and docs/REPRODUCTION.md before distribution or training. No raw PCAP, PKL, weights, private correspondence, device UUIDs or credentials are intentionally distributed. Local paths were sanitized; see SOURCE_FILE_INDEX.csv. Existing artifacts are not evidence of an untouched independent capture.
