"""Additional synthetic robustness checks, kept separate from the labeled benchmark."""
import io, time, csv
from pathlib import Path
from PIL import Image, ImageFilter
import httpx

root = Path(__file__).resolve().parents[1]
image = Image.open(root/'dataset/clean/invoice_clean_01.png').convert('RGB')
variants = {
    'tilted_4deg': image.rotate(4, expand=True, fillcolor='white'),
    'blur_2px': image.filter(ImageFilter.GaussianBlur(2)),
    'low_resolution': image.resize((image.width//3, image.height//3)),
}
with httpx.Client(base_url='http://127.0.0.1:18761',trust_env=False,timeout=150) as api, (root/'docs/evaluation/PHASE7_STRESS.csv').open('w',newline='') as out:
    writer=csv.writer(out)
    writer.writerow(['case','status','risk','review','total','rows','flags','seconds'])
    for case, img in variants.items():
        buf=io.BytesIO()
        img.save(buf,format='PNG')
        start=time.monotonic()
        job=api.post('/analyze',files={'file':(case+'.png',buf.getvalue(),'image/png')}).raise_for_status().json()['job_id']
        while True:
            result=api.get('/result/'+job).raise_for_status().json()
            if result['status'] in ('failed','completed'):
                break
            assert time.monotonic()-start < 150
            time.sleep(.5)
        row=[case,result['status'],result['risk_level'],result['review_required'],str(result['fields'].get('total')),len(result['line_items']),'|'.join(f['name'] for f in result['findings'] if f['status']=='suspicious'),round(time.monotonic()-start,2)]
        print(row,flush=True)
        writer.writerow(row)
        out.flush()
        api.delete('/jobs/'+job).raise_for_status()
        assert api.get('/result/'+job).status_code==404
