import os
from flask import Flask, request, jsonify, render_template
import joblib
import numpy as np
from scipy import sparse as sp

MODEL_PATH = 'final_grouped_director_rf.joblib'
DIRECTOR_LABEL_ENCODER_PATH = 'final_grouped_director_label_encoder.joblib'
CAST_VECTORIZER_PATH = 'final_grouped_director_cast_vectorizer.joblib'
WRITER_ENCODER_PATH = 'writer_label_encoder.joblib'

app = Flask(__name__)

_model = None
_dir_le = None
_cast_vec = None
_writer_le = None

def load_artifacts():
    global _model, _dir_le, _cast_vec, _writer_le
    if _model is None:
        if not all(os.path.exists(p) for p in [MODEL_PATH, DIRECTOR_LABEL_ENCODER_PATH, CAST_VECTORIZER_PATH, WRITER_ENCODER_PATH]):
            raise FileNotFoundError("One or more model artifact files are missing. Ensure notebook steps created them.")
        _model = joblib.load(MODEL_PATH)
        _dir_le = joblib.load(DIRECTOR_LABEL_ENCODER_PATH)
        _cast_vec = joblib.load(CAST_VECTORIZER_PATH)
        _writer_le = joblib.load(WRITER_ENCODER_PATH)

def prepare_features(cast_input: str, writer_name: str):
    load_artifacts()
    if ',' in cast_input:
        cast_list = [c.strip() for c in cast_input.split(',') if c.strip()]
    else:
        cast_list = [c.strip() for c in cast_input.split() if c.strip()]
    cast_str = ' '.join(cast_list)
    cast_vect = _cast_vec.transform([cast_str])
    if writer_name in _writer_le.classes_:
        writer_encoded = _writer_le.transform([writer_name])[0]
    else:
        writer_encoded = 0
    writer_sparse = sp.csr_matrix([[writer_encoded]])
    feats = sp.hstack([cast_vect, writer_sparse])
    return feats, cast_list

def predict_grouped_director(cast_input: str, writer_name: str):
    feats, cast_list = prepare_features(cast_input, writer_name)
    proba = _model.predict_proba(feats)[0]
    pred_idx = int(np.argmax(proba))
    pred_label = _dir_le.inverse_transform([pred_idx])[0]
    top_indices = np.argsort(proba)[-3:][::-1]
    top3 = [{
        'label': _dir_le.inverse_transform([i])[0],
        'probability': float(proba[i])
    } for i in top_indices]
    return {
        'prediction': pred_label,
        'top3': top3,
        'cast_used': cast_list,
        'writer_used': writer_name
    }

@app.route('/', methods=['GET'])
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    data = request.form if request.form else request.json
    if data is None:
        return jsonify({'error': 'No input provided'}), 400
    cast_input = data.get('cast', '')
    writer_name = data.get('writer', '')
    if not cast_input or not writer_name:
        return jsonify({'error': 'Both cast and writer are required'}), 400
    try:
        result = predict_grouped_director(cast_input, writer_name)
        if request.form:
            return render_template('index.html', result=result)
        return jsonify(result)
    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    load_artifacts()
    port = int(os.environ.get('PORT', 5000))
    app.run(host='127.0.0.1', port=port, debug=False)
