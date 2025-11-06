# simple test to POST a generated sample image to the running server
import requests
from PIL import Image, ImageDraw

# create a simple pastel sample image
w, h = 400, 300
img = Image.new('RGB', (w, h), (255, 240, 245))
d = ImageDraw.Draw(img)
for i in range(0, w, 20):
    d.ellipse([i, 20, i+40, 60], fill=(240, 230, 255))
img.save('sample.png')

files = {'image': open('sample.png','rb')}
data = {'style': 'sketch'}
res = requests.post('http://127.0.0.1:5000/cartoonify', files=files, data=data, timeout=30)
if res.status_code == 200:
    with open('test_out.png','wb') as f:
        f.write(res.content)
    print('Saved test_out.png')
else:
    print('Error', res.status_code, res.text)
