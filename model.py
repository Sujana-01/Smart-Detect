import os
import tensorflow as tf

Model = tf.keras.Model
load_model = tf.keras.models.load_model

Input = tf.keras.layers.Input
Dense = tf.keras.layers.Dense


class DeepAutoencoder:

    def __init__(self, input_dim):

        self.input_dim = input_dim

        self.model = self.build_model()

    def build_model(self):

        # Input Layer
        inputs = Input(shape=(self.input_dim,))

        # Encoder
        x = Dense(64, activation="relu")(inputs)
        x = Dense(32, activation="relu")(x)
        latent = Dense(16, activation="relu")(x)

        # Decoder
        x = Dense(32, activation="relu")(latent)
        x = Dense(64, activation="relu")(x)
        outputs = Dense(self.input_dim, activation="sigmoid")(x)

        model = Model(inputs, outputs)

        model.compile(
            optimizer="adam",
            loss="mse"
        )

        return model

    def train(self,
              X_train,
              epochs=60,
              batch_size=64):

        history = self.model.fit(
            X_train,
            X_train,
            epochs=epochs,
            batch_size=batch_size,
            validation_split=0.2,
            verbose=1
        )

        return history

    def predict(self, X):

        return self.model.predict(X)

    def save(self, folder="saved_model"):

        os.makedirs(folder, exist_ok=True)

        self.model.save(
            os.path.join(folder, "autoencoder.keras")
        )

    @staticmethod
    def load(folder="saved_model"):

        model = load_model(
            os.path.join(folder, "autoencoder.keras")
        )

        autoencoder = DeepAutoencoder(
            model.input_shape[1]
        )

        autoencoder.model = model

        return autoencoder