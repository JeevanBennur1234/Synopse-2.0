"""Run against an isolated local hybrid server. Only upload the synthetic benchmark."""
import csv, time, mimetypes, json, sys
from pathlib import Path
import httpx

root = Path(__file__).resolve().parents[1]
out = root / 'docs/evaluation'
with (out/'PHASE5_OCR_COMPARISON.csv').open(encoding='utf-8-sig') as f:
    samples = [r for r in csv.DictReader(f) if r['mode']=='hybrid']
assert len({r['filename'] for r in samples}) == len(samples) == 22
independent = '--independent' in sys.argv
if independent:
    samples = [dict(filename=x['filename'], ground_truth_label=x['label'], group='independent')
               for x in json.loads((root/'dataset/independent/manifest.json').read_text())]
target = 'PHASE7_INDEPENDENT.csv' if independent else 'PHASE7_RESULTS.csv'
with httpx.Client(base_url='http://127.0.0.1:18761', timeout=150, trust_env=False) as client, (out/target).open('w',newline='',encoding='utf8') as stream:
    client.get('/health').raise_for_status()
    bad = client.post('/analyze', files={'file':('unsupported.txt',b'unsupported','text/plain')})
    print('Unsupported upload',bad.status_code)
    assert bad.status_code == 422
    writer = csv.writer(stream)
    writer.writerow('file label status risk score review flags rows table total_check engines pages previews seconds error'.split())
    for sample in samples:
        path = root/'dataset'/sample['group']/sample['filename']
        assert path.resolve().is_relative_to((root/'dataset').resolve()) and path.is_file()
        start = time.monotonic()
        job = None
        data, err, previews = {}, '', 0
        try:
            r = client.post('/analyze',files={'file':(path.name,path.read_bytes(),mimetypes.guess_type(path.name)[0])})
            assert r.status_code==202, r.status_code
            job = '/result/'+r.json()['job_id']
            while time.monotonic()-start < 150:
                data = client.get(job).raise_for_status().json()
                if data['status'] in ('completed','failed'):
                    break
                time.sleep(.5)
            assert data['status']=='completed', data.get('warnings')
            assert data['pages'] and 'line_items' in data
            for page in data['pages']:
                image = client.get(job+'/pages/'+str(page['page'])).raise_for_status()
                assert image.content.startswith(b'\x89PNG')
                previews += 1
            if data['review_required']:
                assert data['manual_review_reasons']
        except Exception as e:
            err = repr(e)[:200]
        finally:
            if job:
                if client.delete(job.replace('/result/','/jobs/')).status_code not in (200,204) or client.get(job).status_code!=404:
                    err += ' cleanup failed'
        findings = data.get('findings',[])
        flags = '|'.join(f['name'] for f in findings if f['status']=='suspicious')
        engines = sorted({e for p in data.get('pages',[]) for e in p['engines_used']})
        total = next((f['status'] for f in findings if f['name']=='invoice_arithmetic_consistency'),'')
        row = [path.name,sample['ground_truth_label'],data.get('status'),data.get('risk_level'),data.get('risk_score'),data.get('review_required'),flags,len(data.get('line_items',[])),data.get('table_status'),total,'+'.join(engines),len(data.get('pages',[])),previews,round(time.monotonic()-start,2),err]
        writer.writerow(row)
        stream.flush()
        print(row,flush=True)
