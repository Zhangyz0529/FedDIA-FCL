from pathlib import Path
import run_method_suite as b
b.ARMS['RESERVOIR']=dict(width=48,freeze=False,replay=True)
b.evaluate(Path('${FED_DIA_PROJECT}/supplementary_data/session_retraining_20261205_v1/reservoir'),'CIC_IDS')
