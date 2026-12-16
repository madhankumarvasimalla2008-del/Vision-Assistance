import os
import cv2
from flask import Flask, Response, render_template_string

app = Flask(__name__)
camera = cv2.VideoCapture(0)

def generate_frames():
    while True:
        success, frame = camera.read()
        if not success:
            break
        ret, buffer = cv2.imencode('.jpg', frame)
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + buffer.tobytes() + b'\r\n')

@app.route('/')
def index():
    return render_template_string("""
        <!DOCTYPE html>
        <html>
        <head><title>Vision Assistance</title></head>
        <body style="background:#111; color:#fff; text-align:center; font-family:sans-serif;">
            <h2>Vision Assistance - Live Feed</h2>
            <img src="/video_feed" style="width:80%; max-width:800px; border:2px solid #444; border-radius:8px;" />
        </body>
        </html>
    """)

@app.route('/video_feed')
def video_feed():
    return Response(generate_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5000))
    app.run(host='0.0.0.0', port=port, debug=True)
