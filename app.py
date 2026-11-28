import os
import urllib.request

import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image

st.set_page_config(page_title="قارئ الأرقام العربية", page_icon="🔢")
st.title("🔢 قارئ الأرقام العربية المكتوبة باليد")

AR_DIGITS = ['٠', '١', '٢', '٣', '٤', '٥', '٦', '٧', '٨', '٩']

MODEL_PATH = 'cnn_digits.keras'
MODEL_URL = 'https://github.com/marcosafwat123456-commits/digits-webapp/releases/download/v1.0/cnn_digits.keras'

@st.cache_resource
def load():
    if not os.path.exists(MODEL_PATH):
        with st.spinner('Downloading model...'):
            urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
    return tf.keras.models.load_model(MODEL_PATH)

model = load()

def prep(img):
    arr = np.array(img.convert('L')).astype('float32')
    ys, xs = np.where(arr > 40)
    if len(xs) == 0:
        return None
    box = (xs.min(), ys.min(), xs.max() + 1, ys.max() + 1)
    h, w = box[3] - box[1], box[2] - box[0]
    s = 20.0 / max(h, w)
    small = img.crop(box).resize((max(1, int(w * s)), max(1, int(h * s))), Image.LANCZOS)
    out = np.zeros((28, 28), dtype='float32')
    oy = (28 - small.height) // 2
    ox = (28 - small.width) // 2
    out[oy:oy + small.height, ox:ox + small.width] = np.array(small)
    return np.where(out > 100, 1.0, 0.0)

file = st.file_uploader("ارفع صورة فيها رقم واحد مكتوب بخط اليد", type=['png', 'jpg', 'jpeg'])
if file:
    img = Image.open(file)
    st.image(img, caption='الصورة الأصلية', width=200)
    arr = prep(img)
    if arr is None:
        st.warning('مش لاقي رقم في الصورة، جرب صورة أوضح')
    else:
        col1, col2 = st.columns(2)
        col1.image(arr, caption='كده الموديل شايفها', width=140)
        probs = model.predict(arr[None, ..., None], verbose=0)[0]
        pred = int(np.argmax(probs))
        col2.header(f'{pred}  ({AR_DIGITS[pred]})')
        col2.write(f'نسبة الثقة: {probs[pred] * 100:.1f}%')
        st.bar_chart({AR_DIGITS[i]: float(probs[i]) for i in range(10)})
