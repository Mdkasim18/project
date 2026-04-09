from tensorflow.keras.applications.resnet50 import ResNet50

def load_resnet_model():
    model = ResNet50(
        weights="imagenet",
        include_top=False,
        pooling="avg"
    )
    return model
