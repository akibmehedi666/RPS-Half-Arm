import flask
import os

app = flask.Flask(__name__, static_folder = "static") 	# initialize a flask object

from RPS_webcam import routes

app.config["MODEL_FOLDER"] = os.path.join(os.path.dirname(__file__), "static", "models")





