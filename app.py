from flask import Flask, render_template, request
import tensorflow as tf
import numpy as np
from PIL import Image

app = Flask(__name__)

# 加载模型
model = tf.keras.models.load_model("cat_dog_model.keras")


# 图片预处理
def preprocess_image(image):

    # 转RGB
    image = image.convert("RGB")

    # 调整大小
    image = image.resize((32, 32))

    # 转numpy
    image = np.array(image)

    # 归一化
    image = image / 255.0

    # 增加维度
    image = np.expand_dims(image, axis=0)

    return image

@app.route("/", methods=["GET", "POST"])
def index():
    result = None

    if request.method == "POST":

        file = request.files["image"]

        if file.filename == "":
            return "请先上传图片！"

        image = Image.open(file)

        processed = preprocess_image(image)

        prediction = model.predict(processed)[0][0]

        # 判断结果
        if prediction > 0.5:

            result = f"这是狗 🐶\n概率：{prediction:.2f}"

        else:

            result = f"这是猫 🐱\n概率：{1 - prediction:.2f}"

    return render_template("index.html", result=result)


if __name__ == "__main__":
    app.run(debug=True)