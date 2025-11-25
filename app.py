import streamlit as st
import tensorflow as tf
from PIL import Image, ImageOps
import numpy as np

# 1. 모델 불러오기
@st.cache_resource
def load_model():
    # 모델 파일 이름이 정확한지 꼭 확인해! (my_ai_model.h5)
    return tf.keras.models.load_model('my_ai_model.h5')

try:
    model = load_model()
except Exception as e:
    st.error(f"모델을 불러오는데 실패했습니다: {e}")
    st.stop()

# 2. 화면 꾸미기
st.title("🤖 AI 사진 판별기")
st.write("사진을 올려주세요. (PNG, JPG 모두 가능)")

uploaded_file = st.file_uploader("사진 선택", type=["jpg", "png", "jpeg"])

if uploaded_file is not None:
    # [핵심 수정 1] 무조건 'RGB(3색)'로 변환하기
    # (PNG 파일은 투명 배경 때문에 4색이라서 에러가 자주 나거든. 이걸 3색으로 강제 통일!)
    image = Image.open(uploaded_file).convert('RGB')
    
    st.image(image, caption='업로드된 사진', use_column_width=True)
    st.write("분석 중...")
    
    # [핵심 수정 2] 사이즈 맞추기
    # 중요! 네가 학습시킨 모델의 크기에 맞춰야 해.
    # - 연습용(비행기/자동차) 모델이었다면: (32, 32)
    # - 실전용(구글 드라이브) 모델이었다면: (224, 224)
    # 일단 (224, 224)로 해둘게. 만약 또 에러 나면 이걸 (32, 32)로 바꿔봐!
    target_size = (224, 224) 
    
    img = image.resize(target_size)
    img_array = np.array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)
    
    # 예측
    try:
        prediction = model.predict(img_array)
        
        # 결과 해석 (연습용 모델일 경우와 실전용 모델일 경우 구조가 다름)
        if prediction.shape[-1] > 1:
            # 연습용 모델 (출력이 10개인 경우)
            score = np.max(prediction)
            label_idx = np.argmax(prediction)
            st.write(f"판별 결과 (연습용 모델): {label_idx}번 클래스일 확률 {score*100:.1f}%")
        else:
            # 실전용 모델 (출력이 1개인 경우)
            score = prediction[0][0]
            st.write("---")
            if score > 0.5:
                st.error(f"⚠️ **AI**가 만든 사진 같습니다! (확률: {score*100:.1f}%)")
            else:
                st.success(f"✅ **사람**이 찍은 사진 같습니다! (확률: {(1-score)*100:.1f}%)")
                
    except Exception as e:
        st.error(f"예측 중 에러 발생: {e}")
        st.info("💡 힌트: 코드 중간에 있는 'target_size' 숫자를 (32, 32)로 바꿔보세요.")
