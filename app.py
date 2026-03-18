import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
import os
import gdown

# --- إعدادات الصفحة ---
st.set_page_config(page_title="Medilab-Plus AI", page_icon="🩺")

# --- دالة تحميل الموديل من Google Drive ---
@st.cache_resource
def load_model_from_drive():
    file_id = '1FcDqvM54vcNT7bdJeiOgNsNTN3H8UZF_'
    url = f'https://drive.google.com/uc?id={file_id}'
    output = 'final_model.h5'
    
    if not os.path.exists(output):
        with st.spinner("جاري تحميل نظام الذكاء الاصطناعي من السحابة... قد يستغرق ذلك دقيقة واحدة."):
            gdown.download(url, output, quiet=False)
    
    return tf.keras.models.load_model(output)

# تحميل الموديل
model = load_model_from_drive()

# أسماء الأمراض
class_names = ['Actinic keratoses', 'Basal cell carcinoma', 'Benign keratosis', 
               'Dermatofibroma', 'Melanoma', 'Melanocytic nevi', 'Vascular lesions']

# --- واجهة المستخدم ---
st.title("🛡️ Medilab-Plus: تشخيص أمراض الجلد")
st.write("قم برفع صورة أو استخدام الكاميرا للحصول على تحليل فوري.")

uploaded_file = st.file_uploader("اختر صورة...", type=["jpg", "png", "jpeg"])

if uploaded_file is not None:
    image = Image.open(uploaded_file)
    st.image(image, caption='الصورة المختارة', use_container_width=True)
    
    if st.button("بدء التشخيص"):
        # معالجة الصورة
        img = image.resize((224, 224))
        img_array = np.array(img) / 255.0
        img_array = np.expand_dims(img_array, axis=0)
        
        # التنبؤ
        predictions = model.predict(img_array)
        score = np.max(predictions) * 100
        result = class_names[np.argmax(predictions)]
        
        # عرض النتيجة
        st.success(f"التشخيص المتوقع: {result}")
        st.info(f"نسبة التأكد: {score:.2f}%")
        st.warning("⚠️ تنبيه: هذا التشخيص استرشادي فقط، يرجى استشارة طبيب مختص.")
