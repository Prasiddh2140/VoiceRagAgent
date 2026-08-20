import glob
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fastapi.testclient import TestClient

import src.rag.api as api

# Non-context TestClient: lifespan (model loading) does NOT run, so this
# validates routing, static serving, CORS and error handling without the GPU.
app = api.app
c = TestClient(app)

print('FRONTEND_DIST dir exists:', api.FRONTEND_DIST.is_dir())

r = c.get('/')
print('GET / ->', r.status_code, '| title:', 'Voice RAG Agent' in r.text,
      '| root div:', '<div id="root"></div>' in r.text, '| bytes:', len(r.content))

assets = [f.replace('\\', '/').split('/dist/')[-1] for f in glob.glob('frontend/dist/assets/*')]
for a in assets[:3]:
    ra = c.get('/' + a)
    print(f'GET /{a} -> {ra.status_code}, bytes={len(ra.content)}')

rh = c.get('/health')
print('GET /health ->', rh.status_code, rh.json().get('status'))

rq = c.post('/query', json={'text': 'hello'})
print('POST /query ->', rq.status_code)

ro = c.get('/openapi.json')
print('GET /openapi.json ->', ro.status_code)

for origin, expect in [
    ('https://prasiddh2140.github.io', 'pages'),
    ('http://127.0.0.1:8123', 'local'),
    ('http://localhost:8123', 'local'),
    ('https://evil.example.com', 'denied'),
]:
    resp = c.get('/health', headers={'Origin': origin})
    print(f'CORS origin {origin} -> allow={resp.headers.get("access-control-allow-origin")!r} ({expect})')