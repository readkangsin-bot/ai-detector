import streamlit as st
import tensorflow as tf
from PIL import Image
import numpy as np

# 1. 아까 다운받은 '뇌 파일' 불러오기
@st.cache_resource
def load_model():
    return tf.keras.models.load_model('my_ai_model.h5')

model = load_model()

# 2. 앱 화면 꾸미기
st.title("🤖 AI 사진 판별기")
st.write("사진을 올려주세요. AI인지 진짜인지 판별해 드립니다!")

# 3. 파일 업로드 버튼 만들기
uploaded_file = st.file_uploader("사진을 선택하세요", type=["jpg", "png", "jpeg"])

if uploaded_file is not None:
    # 4. 사진 보여주기
    image = Image.open(uploaded_file)
    st.image(image, caption='업로드된 사진', use_column_width=True)
    
    # 5. AI한테 물어보기
    st.write("분석 중...")
    
    # (사진을 AI가 볼 수 있게 변환하는 과정)
    img = image.resize((224, 224))
    img_array = np.array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)
    
    # 예측
    prediction = model.predict(img_array)
    score = prediction[0][0] # 0~1 사이의 점수
    
    # 6. 결과 알려주기
    st.write("---")
    if score > 0.5:
        st.error(f"⚠️ 이 사진은 **AI**가 만든 것 같습니다! (확률: {score*100:.1f}%)")
    else:
        st.success(f"✅ 이 사진은 **진짜** 같습니다! (확률: {(1-score)*100:.1f}%)")