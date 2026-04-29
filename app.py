import os
from flask import Flask, render_template, request, jsonify
from werkzeug.utils import secure_filename
from utils.detector import detect_objects
from utils.captioner import generate_caption

app = Flask(__name__)

# ---------------- CONFIG ----------------
UPLOAD_FOLDER = 'static/uploads'
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg'}

os.makedirs(UPLOAD_FOLDER, exist_ok=True)

app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER


# ---------------- HELPER FUNCTIONS ----------------
def allowed_file(filename):
    return '.' in filename and \
           filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS


def determine_theme(caption):
    text = caption.lower()

    nature_keywords = ['tree', 'grass', 'flower', 'forest', 'park',
                       'garden', 'mountain', 'river', 'dog', 'cat',
                       'animal', 'bird', 'horse', 'sky', 'sun']

    urban_keywords = ['car', 'bus', 'truck', 'train', 'plane',
                      'building', 'city', 'street', 'road',
                      'computer', 'screen', 'tech', 'robot', 'machine']

    people_keywords = ['man', 'woman', 'person', 'people',
                       'child', 'boy', 'girl', 'player',
                       'face', 'crowd', 'human']

    if any(word in text for word in people_keywords):
        return 'theme-people'
    elif any(word in text for word in urban_keywords):
        return 'theme-urban'
    elif any(word in text for word in nature_keywords):
        return 'theme-nature'

    return 'theme-default'


# ---------------- ROUTES ----------------
@app.route('/')
def index():
    return render_template('index.html')


@app.route('/home')
def home():
    return render_template('home.html')


@app.route('/about')
def about():
    return render_template('about.html')


@app.route('/team')
def team():
    return render_template('team.html')


@app.route('/system')
def system():
    return render_template('system.html')


@app.route('/analyze', methods=['POST'])
def analyze():

    if 'file' not in request.files:
        return jsonify({'error': 'No file uploaded'}), 400

    file = request.files['file']

    if file.filename == '':
        return jsonify({'error': 'No file selected'}), 400

    if file and allowed_file(file.filename):

        filename = secure_filename(file.filename)
        original_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(original_path)

        try:
            detected_filename = detect_objects(original_path, app.config['UPLOAD_FOLDER'])
            caption = generate_caption(original_path)
        except Exception as e:
            return jsonify({'error': str(e)}), 500

        theme_class = determine_theme(caption)

        return jsonify({
            'original_image': f"/static/uploads/{filename}",
            'detected_image': f"/static/uploads/{detected_filename}",
            'caption': caption,
            'theme': theme_class
        })

    return jsonify({'error': 'Invalid file type. Only PNG, JPG, JPEG allowed.'}), 400


if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)