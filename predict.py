import tensorflow as tf
from tensorflow.keras.preprocessing import image
import numpy as np

model = tf.keras.models.load_model('model/plant_disease_model.h5')

img_path = 'dataset/test/Tomato___Healthy/xxx.jpg'   # replace with your test image
img = image.load_img(img_path, target_size=(128,128))
x = image.img_to_array(img)/255
x = np.expand_dims(x, axis=0)

pred = model.predict(x)
class_names = ['Tomato___Healthy', 'Tomato___Early_blight']
print("Prediction:", class_names[np.argmax(pred)])
