import io
from PIL import Image
import requests

# Create a synthetic test image
img = Image.new('RGB', (640, 480), color=(120, 200, 120))
buf = io.BytesIO()
img.save(buf, format='JPEG')
buf.seek(0)

url = 'http://127.0.0.1:5000/analyze'
files = {'image': ('test.jpg', buf, 'image/jpeg')}
print('Posting to', url)
resp = requests.post(url, files=files)
print('Status:', resp.status_code)
try:
    print('JSON response:')
    print(resp.json())
except Exception:
    print('Text response:')
    print(resp.text)
