from fastapi import FastAPI, UploadFile, File, Request
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from tensorflow.keras.models import load_model
from PIL import Image
import numpy as np
import io, os
from uuid import uuid4

app = FastAPI()

# Static and Uploads directory
app.mount("/static", StaticFiles(directory="static"), name="static")
app.mount("/uploads", StaticFiles(directory="uploads"), name="uploads")

# Jinja2 templates
templates = Jinja2Templates(directory="templates")

# Load model
model = load_model("modelnew.h5")

# Labels
labels = {
    0: "CardBoard",
    1: "Glass",
    2: "Metal",
    3: "Paper",
    4: "Plastic",
    5: "Trash"
}

# Ensure Upload folder exists
os.makedirs("uploads", exist_ok=True)

# Preprocessing function
def preprocess(img: Image.Image):
    img = img.resize((300, 300))
    img_array = np.array(img, dtype="uint8") / 255.0
    return np.expand_dims(img_array, axis=0)  # shape: (1,300,300,3)

@app.get("/", response_class=HTMLResponse)
def form_page(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})

@app.post("/predict", response_class=HTMLResponse)
async def predict(request: Request, file: UploadFile = File(...)):
    # Read file
    contents = await file.read()
    img = Image.open(io.BytesIO(contents)).convert('RGB')

    # Preprocess and predict
    preprocessed_img = preprocess(img)
    prediction = model.predict(preprocessed_img)
    pred_index = int(np.argmax(prediction[0]))
    predicted_class = labels[pred_index]
    probability = round(float(np.max(prediction[0])) * 100, 2)

    # Save uploaded file
    filename = f"{uuid4().hex}_{file.filename}"
    filepath = os.path.join("uploads", filename)
    with open(filepath, "wb") as buffer:
        buffer.write(contents)
    image_url = f"/uploads/{filename}"

    # Render result template
    return templates.TemplateResponse(
        "result.html",
        {
            "request": request,
            "predicted_class": predicted_class,
            "probability": probability,
            "image_url": image_url
        }
    )
   
    
