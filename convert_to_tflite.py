"""
Convert the trained Keras model into a small TFLite file for the web app.

Run from the project folder, with your venv active (TensorFlow is installed there):

    python convert_to_tflite.py                     # uses best_model.keras
    python convert_to_tflite.py ecosort_model.keras # or name another file

It writes ecosort_model.tflite and then CHECKS that the TFLite model gives the
same answers as the original Keras model. If the check fails, do not deploy.
"""
import sys
import numpy as np
import tensorflow as tf

src = sys.argv[1] if len(sys.argv) > 1 else "best_model.keras"
dst = "ecosort_model.tflite"

print("Loading", src)
model = tf.keras.models.load_model(src, compile=False)

# The training-only augmentation layers do nothing at prediction time.
# Remove them so the converted model is as small and simple as possible.
layers_ = [l for l in model.layers if l.name != "augment"]
inp = tf.keras.Input(shape=model.input_shape[1:])
x = inp
for layer in layers_[1:]:          # layers_[0] is the original InputLayer
    x = layer(x)
infer_model = tf.keras.Model(inp, x)

converter = tf.lite.TFLiteConverter.from_keras_model(infer_model)
tflite_bytes = converter.convert()
with open(dst, "wb") as f:
    f.write(tflite_bytes)
print(f"Wrote {dst}: {len(tflite_bytes) / 1e6:.1f} MB")

# ---- verify: same predictions as the Keras model --------------------------------
interp = tf.lite.Interpreter(model_content=tflite_bytes)
interp.allocate_tensors()
inp_d, out_d = interp.get_input_details()[0], interp.get_output_details()[0]
print("TFLite input :", inp_d["shape"], inp_d["dtype"].__name__)
print("TFLite output:", out_d["shape"])

rng = np.random.default_rng(0)
worst, agree, n = 0.0, 0, 20
for _ in range(n):
    img = rng.uniform(0, 255, size=(1, 128, 128, 3)).astype("float32")  # raw 0-255 pixels
    ref = model.predict(img, verbose=0)[0]
    interp.set_tensor(inp_d["index"], img)
    interp.invoke()
    got = interp.get_tensor(out_d["index"])[0]
    worst = max(worst, float(np.abs(ref - got).max()))
    agree += int(ref.argmax() == got.argmax())

print(f"Largest difference in any probability: {worst:.6f}")
print(f"Same top class on {agree}/{n} test images")
if worst > 1e-3 or agree != n:
    sys.exit("CHECK FAILED: the TFLite model does not match the Keras model. Do not deploy it.")
print("CHECK PASSED. Upload ecosort_model.tflite to your GitHub repo.")
