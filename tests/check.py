"""Small end-to-end CPU examples. Run with make check."""
import json
from pathlib import Path

out = Path(__file__).resolve().parents[1] / 'build'

def read(name):
    return json.loads((out / (name + '.json')).read_text())

for name, count in [('particles', 3), ('union', 1), ('aperture', 1)]:
    data = read(name)
    rows = data['runs'] if name != 'aperture' else data['results']
    assert len(rows) == count
    for r in rows:
        assert r['endpoint_status'] == 'voxel_eliminated_fp64', r
        assert r['overlap_pairs'] == r['surviving_voxels'] == 0
        assert 0 < r['final_coverage'] < 1
        print(r['shape_id'], round(r['final_coverage'], 6))
assert [x['overlap_pairs'] for x in read('periodic')['results']] == [0, 1]
