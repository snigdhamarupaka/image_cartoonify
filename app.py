from flask import Flask, render_template, request, send_file, jsonify
import io
from PIL import Image
import numpy as np
import cv2
from cartoonify_clean import cartoonify_image

app = Flask(__name__)


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/cartoonify', methods=['POST'])
def cartoonify_endpoint():
    if 'image' not in request.files:
        return jsonify({'error': 'no image uploaded'}), 400
    file = request.files['image']
    img = Image.open(file.stream).convert('RGB')
    # convert PIL to OpenCV BGR
    img_np = np.array(img)[:, :, ::-1].copy()

    try:
        out_bgr = cartoonify_image(img_np)
    except Exception as e:
        return jsonify({'error': str(e)}), 500

    # convert BGR to RGB and send
    out_rgb = cv2.cvtColor(out_bgr, cv2.COLOR_BGR2RGB)
    out_pil = Image.fromarray(out_rgb)
    buf = io.BytesIO()
    out_pil.save(buf, format='PNG')
    buf.seek(0)
    return send_file(buf, mimetype='image/png')


if __name__ == '__main__':
    # Run without the reloader so background terminal stays running during tests
    app.run(host='0.0.0.0', port=5000, debug=False)

