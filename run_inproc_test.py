from io import BytesIO
from PIL import Image, ImageDraw

# build sample image
img = Image.new('RGB', (320, 240), (240, 200, 230))
d = ImageDraw.Draw(img)
d.ellipse((60, 40, 140, 120), fill=(255, 220, 230))
buf = BytesIO()
img.save(buf, format='PNG')
buf.seek(0)

# test client
from app import app
client = app.test_client()

data = {
    'style': 'sketch',
    'image': (buf, 'sample.png')
}

resp = client.post('/cartoonify', data=data, content_type='multipart/form-data')
print('status_code=', resp.status_code)
# try to parse json
try:
    print('json:', resp.get_json())
except Exception:
    pass

if resp.status_code == 200:
    with open('inproc_debug_out.png', 'wb') as f:
        f.write(resp.data)
    print('Wrote inproc_debug_out.png, size=', len(resp.data))
else:
    print('resp.data len=', len(resp.data))
