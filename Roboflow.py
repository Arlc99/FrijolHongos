
from roboflow import Roboflow

rf = Roboflow(api_key="DxDcgDnhtHbAkwLSdAb3")
project = rf.workspace("proyectofrijol").project("my-first-project-sb51q")
version = project.version(1)
dataset = version.download("yolov11")
