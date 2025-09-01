import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.datasets import cifar10

# Carregar dataset de exemplo (pode trocar por imagens próprias)
(x_train, y_train), (x_test, y_test) = cifar10.load_data()

# Filtrar apenas gatos (classe 3) e cachorros (classe 5)
train_filter = (y_train == 3) | (y_train == 5)
test_filter = (y_test == 3) | (y_test == 5)

x_train, y_train = x_train[train_filter.squeeze()], y_train[train_filter].squeeze()
x_test, y_test = x_test[test_filter.squeeze()], y_test[test_filter].squeeze()

# Normalizar
x_train, x_test = x_train / 255.0, x_test / 255.0
y_train = (y_train == 5).astype(int)  # 0 = gato, 1 = cachorro
y_test = (y_test == 5).astype(int)

# Modelo simples CNN
model = models.Sequential([
    layers.Conv2D(32, (3,3), activation='relu', input_shape=(32,32,3)),
    layers.MaxPooling2D(2,2),
    layers.Flatten(),
    layers.Dense(64, activation='relu'),
    layers.Dense(1, activation='sigmoid')
])

model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
model.fit(x_train, y_train, epochs=5, validation_data=(x_test, y_test))
