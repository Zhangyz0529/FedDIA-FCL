"""Verify public hashes, syntax, JSON and historical-to-public runner bindings."""
import ast, csv, hashlib, json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
def main():
    expected=json.loads((ROOT/'SHA256SUMS.json').read_text())
    for rel,h in expected.items():
        p=ROOT/rel
        assert p.is_file() and hashlib.sha256(p.read_bytes()).hexdigest()==h,rel
    py=js=0
    for p in ROOT.rglob('*'):
        if p.suffix=='.py':ast.parse(p.read_text());py+=1
        elif p.suffix=='.json':json.loads(p.read_text());js+=1
    rows=list(csv.DictReader((ROOT/'metadata/PUBLIC_RUNNER_BINDING.csv').open()))
    assert len(rows)==93
    for r in rows:assert hashlib.sha256((ROOT/r['public_runner']).read_bytes()).hexdigest()==r['public_runner_sha256']
    for name,n in [('CONFIRMATORY_RUNNER_BINDING.csv',306),('RESOURCE_RUNNER_BINDING.csv',120),('FIXED_EXPOSURE_BINDING.csv',40)]:
        items=list(csv.DictReader((ROOT/'metadata'/name).open()));assert len(items)==n,(name,len(items))
        for r in items:assert hashlib.sha256((ROOT/r['public_runner']).read_bytes()).hexdigest()==r['public_runner_sha256']
    print(json.dumps(dict(status='PASS',file_hashes=len(expected),python_sources=py,json_files=js,
                         formal93_public_bindings=True,new_cohort_public_bindings=True,
                         training_or_raw_rebuild_verified=False)))

if __name__=='__main__':main()
