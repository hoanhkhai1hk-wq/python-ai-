import tensorflow as tf
from tensorflow.keras import layers, models
import numpy as np

# 使用 CIFAR10 数据集
(x_train, y_train), (x_test, y_test) = tf.keras.datasets.cifar10.load_data()

# 只保留猫和狗
# 猫 = 3
# 狗 = 5

train_filter = np.where((y_train == 3) | (y_train == 5))[0]
test_filter = np.where((y_test == 3) | (y_test == 5))[0]

x_train, y_train = x_train[train_filter], y_train[train_filter]
x_test, y_test = x_test[test_filter], y_test[test_filter]

# 转换标签
y_train = (y_train == 5).astype(int)
y_test = (y_test == 5).astype(int)

# 归一化
x_train = x_train / 255.0
x_test = x_test / 255.0

print("训练数据:", x_train.shape)

# 创建模型
model = models.Sequential([

    layers.Conv2D(32, (3,3), activation='relu', input_shape=(32,32,3)),
    layers.MaxPooling2D(),

    layers.Conv2D(64, (3,3), activation='relu'),
    layers.MaxPooling2D(),

    layers.Conv2D(128, (3,3), activation='relu'),

    layers.Flatten(),

    layers.Dense(128, activation='relu'),

    layers.Dense(1, activation='sigmoid')
])

# 编译
model.compile(
    optimizer='adam',
    loss='binary_crossentropy',
    metrics=['accuracy']
)

# 训练
history = model.fit(
    x_train,
    y_train,
    epochs=50,
    validation_data=(x_test, y_test)
)

# 保存模型
model.save("cat_dog_model.keras")

print("模型训练完成！")