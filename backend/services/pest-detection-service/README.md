# 🔬 Pest Detection Service

A Flask microservice that uses a pre-trained TensorFlow/Keras model to detect **38 crop diseases** from leaf images. Returns disease name, severity, treatment plan, organic alternatives, and prevention tips.

---

## 📁 Folder Structure

```
pest-detection-service/
├── app/
│   ├── main.py           # Flask API (this service)
│   └── __init__.py
├── models/
│   └── pest_detection_model.h5   # ⚠️ Download separately (see below)
├── Dockerfile
└── requirements.txt
```

---

## ⚙️ Setup & Installation

### 1. Install Dependencies

```bash
cd backend/services/pest-detection-service
pip install -r requirements.txt
```

### 2. Download the Model

This service uses a CNN model trained on the **PlantVillage dataset** (38 classes).

**Option A — Use a pre-trained model from Kaggle:**
1. Go to: https://www.kaggle.com/datasets/vipoooool/new-plant-diseases-dataset
2. Download and train, or use any compatible `.h5` model
3. Place the file at: `models/pest_detection_model.h5`

**Option B — Train your own model:**
The model expects:
- Input shape: `(224, 224, 3)` — RGB images resized to 224×224
- Output: 38 classes (see `CLASS_NAMES` in `main.py`)
- Architecture: Any CNN (VGG16, ResNet50, MobileNetV2 recommended)

### 3. Run the Service

```bash
uvicorn app.main:app --reload --port 5000
# OR
python app/main.py
```

Service will start at: `http://localhost:5000`

---

## 🌐 API Endpoints

### `POST /detect-pest`
Upload a crop leaf image to detect disease.

**Request:**
```
Content-Type: multipart/form-data
Body: image = <file>   (JPG, PNG, or WEBP, max 10MB)
```

**Response:**
```json
{
  "pest_name": "Tomato - Late blight",
  "raw_class": "Tomato___Late_blight",
  "confidence": 91.4,
  "is_healthy": false,
  "severity": "critical",
  "severity_color": "darkred",
  "urgency": "URGENT: This can destroy entire tomato fields within 1 week...",
  "solution": "Apply mancozeb or chlorothalonil fungicide immediately...",
  "organic_solution": "Apply copper-based Bordeaux mixture...",
  "prevention": "Plant resistant varieties. Avoid planting near potatoes...",
  "top_predictions": [
    { "disease": "Tomato - Late blight", "confidence": 91.4 },
    { "disease": "Tomato - Early blight", "confidence": 5.2 },
    { "disease": "Potato - Late blight", "confidence": 2.1 }
  ],
  "disclaimer": "This is an AI-powered estimate..."
}
```

---

### `GET /health`
Check if the service and model are running.

```json
{
  "status": "healthy",
  "model_loaded": true,
  "supported_classes": 38
}
```

---

### `GET /classes`
Returns all 38 supported crop/disease classes.

```json
{
  "total": 38,
  "classes": ["Apple - Apple scab", "Apple - Black rot", "..."]
}
```

---

## 🌾 Supported Crops & Diseases (38 Classes)

| Crop | Diseases Detected |
|------|-------------------|
| Apple | Apple scab, Black rot, Cedar apple rust, Healthy |
| Blueberry | Healthy |
| Cherry | Powdery mildew, Healthy |
| Corn (Maize) | Cercospora leaf spot, Common rust, Northern leaf blight, Healthy |
| Grape | Black rot, Esca (Black Measles), Leaf blight, Healthy |
| Orange | Haunglongbing (Citrus greening) |
| Peach | Bacterial spot, Healthy |
| Bell Pepper | Bacterial spot, Healthy |
| Potato | Early blight, Late blight, Healthy |
| Raspberry | Healthy |
| Soybean | Healthy |
| Squash | Powdery mildew |
| Strawberry | Leaf scorch, Healthy |
| Tomato | Bacterial spot, Early blight, Late blight, Leaf mold, Septoria leaf spot, Spider mites, Target spot, Yellow leaf curl virus, Mosaic virus, Healthy |

---

## 🐳 Docker

```bash
docker build -t pest-detection-service .
docker run -p 5000:5000 \
  -v $(pwd)/models:/app/models \
  pest-detection-service
```

---

## 📝 Environment Variables

| Variable | Description | Default |
|----------|-------------|---------|
| `PORT` | Port to run the service | `5000` |
| `DEBUG` | Enable Flask debug mode | `False` |

---

## 🔗 Frontend

The companion frontend UI is available at `frontend/pest-detection.html`.  
It provides a drag-and-drop image uploader and displays the full analysis result with severity indicators, treatment plans, and top-3 predictions.

---

## ⚠️ Notes

- The model file (`.h5`) is **not included** in this repo due to file size. Download from Kaggle (see setup above).
- Always verify AI results with a local agricultural officer or Krishi Vigyan Kendra (KVK) before applying treatments.
- This service is designed to work alongside the existing `chat-service` and `market-service` microservices.
