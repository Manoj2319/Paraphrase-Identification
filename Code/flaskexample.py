# -*- coding: utf-8 -*-
import featurizer
import joblib
from flask import Flask, render_template, request

app = Flask(__name__)

# Load trained models
tdm_vocabulary = joblib.load(r'Models1/tdm_vocabulary.pkl')
tdm_model = joblib.load(r'Models1/tdm_model.pkl')

tfidf_vocabulary = joblib.load(r'Models1/tfidf_vocabulary.pkl')
tfidf_model = joblib.load(r'Models1/tfidf_model.pkl')


def get_class(sentence1, sentence2, method):
    if method == 'DTM':
        v1 = tdm_vocabulary.transform([sentence1]).todense()
        v2 = tdm_vocabulary.transform([sentence2]).todense()
        feat = featurizer.get_features(v1, v2)
        prob = tdm_model.predict_proba(feat)[0][1]

    elif method == 'TFIDF':
        v1 = tfidf_vocabulary.transform([sentence1]).todense()
        v2 = tfidf_vocabulary.transform([sentence2]).todense()
        feat = featurizer.get_features(v1, v2)
        prob = tfidf_model.predict_proba(feat)[0][1]

    else:
        prob = 0.0

    return prob


@app.route('/')
def home():
    return render_template('student.html')


@app.route('/resul', methods=['POST'])
def result():
    s1 = request.form['textarea1']
    s2 = request.form['textarea2']
    method = request.form['radioButton']

    probability = get_class(s1, s2, method)

    if probability > 0.9:
        label = "Paraphrase"
    elif probability < 0.5:
        label = "Not a Paraphrase"
    else:
        label = "Semi Paraphrase"

    return render_template(
        'resul.html',
        sentence1=s1,
        sentence2=s2,
        method=method,
        probability=round(probability, 3),
        label=label
    )


if __name__ == '__main__':
    app.run(debug=True)
