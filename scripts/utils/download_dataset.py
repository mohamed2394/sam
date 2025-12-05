from roboflow import Roboflow
rf = Roboflow(api_key="sklIZD04iZq3ldsDkLDH")
project = rf.workspace("ali-eren-altindag").project("mixed-ialny")
version = project.version(1)
dataset = version.download("yolov8")
                
