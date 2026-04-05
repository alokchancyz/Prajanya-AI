# pest-detection-service/app/main.py
# Enhanced by contributor: Complete solutions DB, severity levels, treatment urgency

from flask import Flask, request, jsonify
from flask_cors import CORS
import tensorflow as tf
from PIL import Image
import numpy as np
import io
import os

# --- Configuration & Setup ---
app = Flask(__name__)
CORS(app)

# --- Model Loading ---
MODEL_PATH = os.path.join(os.path.dirname(__file__), '..', 'models', 'pest_detection_model.h5')

CLASS_NAMES = [
    'Apple___Apple_scab', 'Apple___Black_rot', 'Apple___Cedar_apple_rust', 'Apple___healthy',
    'Blueberry___healthy', 'Cherry_(including_sour)___Powdery_mildew', 'Cherry_(including_sour)___healthy',
    'Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot', 'Corn_(maize)___Common_rust_',
    'Corn_(maize)___Northern_Leaf_Blight', 'Corn_(maize)___healthy', 'Grape___Black_rot',
    'Grape___Esca_(Black_Measles)', 'Grape___Leaf_blight_(Isariopsis_Leaf_Spot)', 'Grape___healthy',
    'Orange___Haunglongbing_(Citrus_greening)', 'Peach___Bacterial_spot', 'Peach___healthy',
    'Pepper,_bell___Bacterial_spot', 'Pepper,_bell___healthy', 'Potato___Early_blight',
    'Potato___Late_blight', 'Potato___healthy', 'Raspberry___healthy', 'Soybean___healthy',
    'Squash___Powdery_mildew', 'Strawberry___Leaf_scorch', 'Strawberry___healthy',
    'Tomato___Bacterial_spot', 'Tomato___Early_blight', 'Tomato___Late_blight', 'Tomato___Leaf_Mold',
    'Tomato___Septoria_leaf_spot', 'Tomato___Spider_mites Two-spotted_spider_mite',
    'Tomato___Target_Spot', 'Tomato___Tomato_Yellow_Leaf_Curl_Virus', 'Tomato___Tomato_mosaic_virus',
    'Tomato___healthy'
]

try:
    model = tf.keras.models.load_model(MODEL_PATH)
    print(f"✅ Model loaded successfully from {MODEL_PATH}")
except Exception as e:
    print(f"❌ Error loading model: {e}")
    print(f"🌾 Please ensure the model file exists at the path: {MODEL_PATH}")
    model = None

# --- Enhanced Solutions Database ---
# Each entry contains: solution, severity (low/medium/high/critical), urgency, organic_option
SOLUTIONS_DB = {
    "Apple___Apple_scab": {
        "solution": "Apply sulfur or copper-based fungicides at bud break. Remove fallen infected leaves to reduce fungal spore load. Prune to improve air circulation within the canopy.",
        "organic_solution": "Use neem oil spray every 7–10 days. Apply compost tea to boost plant immunity.",
        "severity": "medium",
        "urgency": "Act within 1–2 weeks to prevent spread.",
        "prevention": "Plant scab-resistant apple varieties. Avoid overhead irrigation."
    },
    "Apple___Black_rot": {
        "solution": "Prune and destroy all infected branches, mummified fruits, and cankers. Apply captan or thiophanate-methyl fungicides during the growing season.",
        "organic_solution": "Remove infected material immediately. Apply copper-based sprays as a preventive measure.",
        "severity": "high",
        "urgency": "Act immediately — this spreads rapidly to healthy fruit.",
        "prevention": "Maintain proper tree nutrition. Avoid wounding trees during pruning."
    },
    "Apple___Cedar_apple_rust": {
        "solution": "Apply myclobutanil or mancozeb fungicides from pink bud stage through early summer. Remove nearby cedar/juniper trees if possible.",
        "organic_solution": "Apply sulfur-based fungicide every 7 days during wet spring conditions.",
        "severity": "medium",
        "urgency": "Treat in spring before spores release from cedar galls.",
        "prevention": "Plant rust-resistant apple varieties. Avoid planting near juniper trees."
    },
    "Apple___healthy": {
        "solution": "No disease detected. Your apple crop looks healthy!",
        "organic_solution": "Continue regular monitoring and balanced fertilization.",
        "severity": "none",
        "urgency": "No immediate action needed.",
        "prevention": "Continue regular scouting every 7–10 days. Maintain good orchard sanitation."
    },
    "Blueberry___healthy": {
        "solution": "No disease detected. Your blueberry crop is healthy!",
        "organic_solution": "Maintain soil pH between 4.5–5.5 for optimal health.",
        "severity": "none",
        "urgency": "No immediate action needed.",
        "prevention": "Monitor regularly. Ensure proper soil acidity and drainage."
    },
    "Cherry_(including_sour)___Powdery_mildew": {
        "solution": "Apply sulfur or trifloxystrobin fungicide at first sign of infection. Remove and destroy heavily infected shoots and leaves.",
        "organic_solution": "Spray diluted potassium bicarbonate solution (1 tbsp per litre of water). Improve air circulation by pruning.",
        "severity": "medium",
        "urgency": "Treat within 1 week to prevent fruit quality loss.",
        "prevention": "Avoid excess nitrogen fertilization. Plant in well-ventilated areas."
    },
    "Cherry_(including_sour)___healthy": {
        "solution": "No disease detected. Your cherry crop is healthy!",
        "organic_solution": "Regular compost application helps maintain plant immunity.",
        "severity": "none",
        "urgency": "No immediate action needed.",
        "prevention": "Scout regularly. Ensure good air flow between trees."
    },
    "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot": {
        "solution": "Apply azoxystrobin or pyraclostrobin fungicide at early disease onset. Rotate crops with non-host plants for at least 1 year.",
        "organic_solution": "Rotate crops. Remove infected plant debris after harvest. Use resistant hybrids.",
        "severity": "high",
        "urgency": "Apply fungicide at first lesion appearance, especially in high-humidity areas.",
        "prevention": "Use certified disease-resistant hybrid seeds. Avoid minimum tillage in high-risk fields."
    },
    "Corn_(maize)___Common_rust_": {
        "solution": "Apply triazole or strobilurin fungicides when rust pustules first appear. In severe cases, a second application after 14 days may be needed.",
        "organic_solution": "Use resistant varieties. Apply sulfur dust in early stages. Increase plant spacing.",
        "severity": "medium",
        "urgency": "Apply fungicide before disease reaches the ear leaf for best yield protection.",
        "prevention": "Plant rust-resistant corn hybrids. Avoid late planting in rust-prone areas."
    },
    "Corn_(maize)___Northern_Leaf_Blight": {
        "solution": "Apply propiconazole or azoxystrobin at early infection. Remove infected debris post-harvest to reduce next-season inoculum.",
        "organic_solution": "Use resistant varieties and practice deep plowing to bury infected debris.",
        "severity": "high",
        "urgency": "Treat before disease reaches the ear leaf — yield loss can be 30–50% if untreated.",
        "prevention": "Rotate with soybean or other non-host crops. Use blight-tolerant hybrid seeds."
    },
    "Corn_(maize)___healthy": {
        "solution": "No disease detected. Your maize crop is healthy!",
        "organic_solution": "Maintain regular monitoring and proper irrigation.",
        "severity": "none",
        "urgency": "No immediate action needed.",
        "prevention": "Scout every week during the growing season. Manage soil nitrogen carefully."
    },
    "Grape___Black_rot": {
        "solution": "Apply mancozeb or myclobutanil fungicides starting at bud break. Remove mummified berries and infected canes before new season growth.",
        "organic_solution": "Use copper-based Bordeaux mixture. Remove all infected material immediately.",
        "severity": "high",
        "urgency": "Act immediately — this can destroy 80%+ of yield if uncontrolled.",
        "prevention": "Ensure good canopy ventilation. Remove and destroy mummified fruit from previous season."
    },
    "Grape___Esca_(Black_Measles)": {
        "solution": "There is no cure for Esca — manage symptoms by removing severely affected vines. Apply trunk wound protectants after pruning. Avoid pruning in wet conditions.",
        "organic_solution": "Protect pruning wounds with Trichoderma-based biological paste. Remove dead wood.",
        "severity": "critical",
        "urgency": "Long-term management required. Consult a viticulture expert immediately.",
        "prevention": "Use clean pruning tools. Apply wound sealant after every pruning cut."
    },
    "Grape___Leaf_blight_(Isariopsis_Leaf_Spot)": {
        "solution": "Apply copper oxychloride or mancozeb fungicides. Remove and destroy infected leaves promptly.",
        "organic_solution": "Use neem oil or copper sprays. Ensure good canopy air flow through trellising.",
        "severity": "medium",
        "urgency": "Apply treatment within 1 week to prevent defoliation.",
        "prevention": "Train vines to promote airflow. Avoid wetting leaves during irrigation."
    },
    "Grape___healthy": {
        "solution": "No disease detected. Your grape vine is healthy!",
        "organic_solution": "Maintain balanced fertilization and regular canopy management.",
        "severity": "none",
        "urgency": "No immediate action needed.",
        "prevention": "Monitor regularly for early signs of powdery mildew and black rot."
    },
    "Orange___Haunglongbing_(Citrus_greening)": {
        "solution": "There is currently no cure for HLB. Remove and destroy infected trees to prevent spread. Control the Asian citrus psyllid vector with imidacloprid or abamectin insecticides.",
        "organic_solution": "Use reflective mulches to deter psyllids. Apply kaolin clay sprays. Remove infected trees immediately.",
        "severity": "critical",
        "urgency": "URGENT: This disease is fatal and spreads via insect vectors. Report to your local agriculture department.",
        "prevention": "Use certified disease-free nursery stock. Install psyllid monitoring traps. Quarantine infected areas."
    },
    "Peach___Bacterial_spot": {
        "solution": "Apply copper hydroxide or oxytetracycline sprays starting at bud swell. Avoid overhead irrigation to reduce leaf wetness.",
        "organic_solution": "Apply copper-based sprays. Prune to improve air circulation. Remove infected leaves.",
        "severity": "medium",
        "urgency": "Start treatment in early spring before rain events for best protection.",
        "prevention": "Plant resistant varieties. Use drip irrigation instead of overhead sprinklers."
    },
    "Peach___healthy": {
        "solution": "No disease detected. Your peach tree is healthy!",
        "organic_solution": "Apply compost and maintain balanced soil nutrition.",
        "severity": "none",
        "urgency": "No immediate action needed.",
        "prevention": "Monitor regularly. Apply preventive copper sprays in early spring."
    },
    "Pepper,_bell___Bacterial_spot": {
        "solution": "Apply copper-based bactericides. Remove infected plants and avoid working in wet fields to prevent spreading. Use disease-free seeds.",
        "organic_solution": "Use certified disease-free seed. Apply copper hydroxide sprays. Rotate with non-solanaceous crops.",
        "severity": "high",
        "urgency": "Remove infected plants within 2–3 days to prevent epidemic spread.",
        "prevention": "Use resistant pepper varieties. Avoid overhead irrigation. Rotate crops every 2 years."
    },
    "Pepper,_bell___healthy": {
        "solution": "No disease detected. Your bell pepper crop is healthy!",
        "organic_solution": "Maintain soil moisture and provide balanced fertilization.",
        "severity": "none",
        "urgency": "No immediate action needed.",
        "prevention": "Monitor for signs of bacterial spot, especially after rainfall."
    },
    "Potato___Early_blight": {
        "solution": "Apply chlorothalonil or azoxystrobin fungicide at first sign of lesions. Ensure adequate potassium fertilization to strengthen plant immunity.",
        "organic_solution": "Apply copper-based fungicide. Remove lower infected leaves. Avoid over-irrigation.",
        "severity": "medium",
        "urgency": "Treat within 1–2 weeks. Early-season infections can significantly reduce yield.",
        "prevention": "Use certified seed potatoes. Rotate crops every 3 years. Maintain proper plant nutrition."
    },
    "Potato___Late_blight": {
        "solution": "Apply mancozeb or cymoxanil fungicide immediately. Destroy infected foliage — do NOT compost it. Harvest early if infection is severe.",
        "organic_solution": "Apply copper-based Bordeaux mixture preventively. Destroy all infected material by burning.",
        "severity": "critical",
        "urgency": "URGENT: Late blight can destroy an entire crop in 7–10 days under humid conditions.",
        "prevention": "Plant certified blight-resistant varieties. Monitor weather forecasts for blight-risk conditions."
    },
    "Potato___healthy": {
        "solution": "No disease detected. Your potato crop is healthy!",
        "organic_solution": "Continue regular hilling and balanced fertilization.",
        "severity": "none",
        "urgency": "No immediate action needed.",
        "prevention": "Scout twice weekly during warm, humid periods when blight risk is highest."
    },
    "Raspberry___healthy": {
        "solution": "No disease detected. Your raspberry crop is healthy!",
        "organic_solution": "Mulch with straw to retain moisture and suppress weeds.",
        "severity": "none",
        "urgency": "No immediate action needed.",
        "prevention": "Prune old canes after harvest to improve airflow and reduce disease risk."
    },
    "Soybean___healthy": {
        "solution": "No disease detected. Your soybean crop is healthy!",
        "organic_solution": "Maintain proper row spacing for airflow. Inoculate with Rhizobium bacteria at planting.",
        "severity": "none",
        "urgency": "No immediate action needed.",
        "prevention": "Scout regularly for aphids and soybean rust, especially mid-season."
    },
    "Squash___Powdery_mildew": {
        "solution": "Apply potassium bicarbonate, sulfur, or trifloxystrobin fungicide. Remove heavily infected leaves. Improve plant spacing for better airflow.",
        "organic_solution": "Spray diluted milk (40% milk, 60% water) on infected leaves. Apply neem oil every 7 days.",
        "severity": "medium",
        "urgency": "Treat within 1 week to prevent premature defoliation.",
        "prevention": "Plant powdery mildew-resistant varieties. Avoid evening watering."
    },
    "Strawberry___Leaf_scorch": {
        "solution": "Apply captan or myclobutanil fungicide. Remove and destroy infected leaves. Avoid overhead irrigation.",
        "organic_solution": "Apply copper-based sprays. Remove infected leaves. Ensure proper plant spacing.",
        "severity": "medium",
        "urgency": "Treat before flowering season to protect fruit quality.",
        "prevention": "Use drip irrigation. Plant in well-drained soil. Use certified disease-free transplants."
    },
    "Strawberry___healthy": {
        "solution": "No disease detected. Your strawberry crop is healthy!",
        "organic_solution": "Apply straw mulch to prevent soil splash onto leaves.",
        "severity": "none",
        "urgency": "No immediate action needed.",
        "prevention": "Monitor regularly. Avoid excess nitrogen which promotes lush growth susceptible to disease."
    },
    "Tomato___Bacterial_spot": {
        "solution": "Apply copper-based bactericides weekly during wet weather. Remove and destroy infected plant material. Avoid working among plants when foliage is wet.",
        "organic_solution": "Use copper hydroxide spray. Remove infected leaves. Use drip irrigation.",
        "severity": "high",
        "urgency": "Apply treatment within 3–5 days to prevent rapid spread during rainy periods.",
        "prevention": "Use certified disease-free seed. Rotate tomato crops every 2–3 years."
    },
    "Tomato___Early_blight": {
        "solution": "Apply chlorothalonil or mancozeb at first lesion appearance. Remove lower infected leaves. Mulch around plants to prevent soil splash.",
        "organic_solution": "Apply copper fungicide or neem oil spray. Remove infected foliage promptly.",
        "severity": "medium",
        "urgency": "Treat within 1 week, especially in warm and humid weather.",
        "prevention": "Rotate crops every 2 years. Avoid overhead watering. Stake plants for better airflow."
    },
    "Tomato___Late_blight": {
        "solution": "Apply mancozeb or chlorothalonil fungicide immediately. Destroy all infected plant material by burning — do not compost. Consider early harvest if infection is widespread.",
        "organic_solution": "Apply copper-based Bordeaux mixture preventively and after rain events. Destroy infected plants.",
        "severity": "critical",
        "urgency": "URGENT: This can destroy entire tomato fields within 1 week under cool, wet conditions.",
        "prevention": "Plant resistant varieties. Avoid planting near potatoes. Monitor blight forecasts."
    },
    "Tomato___Leaf_Mold": {
        "solution": "Apply chlorothalonil or copper-based fungicide. Improve greenhouse ventilation and reduce humidity below 85%. Remove infected leaves.",
        "organic_solution": "Apply potassium bicarbonate spray. Improve ventilation. Space plants adequately.",
        "severity": "medium",
        "urgency": "Treat within 1 week, especially in greenhouses with poor ventilation.",
        "prevention": "Maintain low humidity in greenhouses. Use resistant tomato varieties."
    },
    "Tomato___Septoria_leaf_spot": {
        "solution": "Apply mancozeb or chlorothalonil fungicide. Remove and destroy lower infected leaves. Avoid overhead irrigation.",
        "organic_solution": "Apply copper spray. Remove infected leaves. Use mulch to prevent soil splash.",
        "severity": "medium",
        "urgency": "Treat promptly after first spots appear to prevent upward spread on the plant.",
        "prevention": "Rotate tomato crops every 3 years. Stake and tie plants to improve airflow."
    },
    "Tomato___Spider_mites Two-spotted_spider_mite": {
        "solution": "Apply acaricide (e.g., abamectin or spiromesifen). Spray underside of leaves thoroughly. Introduce predatory mites (Phytoseiulus persimilis) as a biological control.",
        "organic_solution": "Spray plants with strong water jets to dislodge mites. Apply neem oil or insecticidal soap every 5–7 days.",
        "severity": "high",
        "urgency": "Treat within 3–5 days — mite populations can double every 3–5 days in hot, dry conditions.",
        "prevention": "Maintain adequate soil moisture. Avoid dusty field conditions. Scout leaf undersides weekly."
    },
    "Tomato___Target_Spot": {
        "solution": "Apply azoxystrobin or pyraclostrobin fungicide at first symptoms. Remove infected lower leaves to slow disease progression.",
        "organic_solution": "Apply copper-based fungicide. Prune lower leaves for better airflow.",
        "severity": "medium",
        "urgency": "Treat within 1–2 weeks to prevent significant defoliation.",
        "prevention": "Use drip irrigation. Stake plants. Avoid dense planting."
    },
    "Tomato___Tomato_Yellow_Leaf_Curl_Virus": {
        "solution": "There is no cure once infected. Remove and destroy infected plants immediately. Control whitefly vectors with imidacloprid or reflective mulches. Plant resistant varieties.",
        "organic_solution": "Use yellow sticky traps to monitor and reduce whitefly populations. Apply neem oil to deter vectors. Remove infected plants.",
        "severity": "critical",
        "urgency": "URGENT: Remove infected plants within 24 hours to prevent whitefly spread to healthy plants.",
        "prevention": "Plant resistant varieties. Use insect-proof nets in nurseries. Monitor whitefly populations weekly."
    },
    "Tomato___Tomato_mosaic_virus": {
        "solution": "There is no chemical cure. Remove and destroy infected plants. Disinfect tools with 10% bleach solution after use. Avoid using tobacco products near plants.",
        "organic_solution": "Remove infected plants. Wash hands thoroughly before handling plants. Disinfect tools.",
        "severity": "high",
        "urgency": "Remove infected plants immediately to prevent mechanical spread.",
        "prevention": "Use resistant varieties. Do not handle plants after using tobacco products. Control aphid vectors."
    },
    "Tomato___healthy": {
        "solution": "No disease detected. Your tomato crop is healthy!",
        "organic_solution": "Continue regular monitoring and balanced fertilization with calcium to prevent blossom-end rot.",
        "severity": "none",
        "urgency": "No immediate action needed.",
        "prevention": "Scout every 3–5 days during warm, humid periods. Use mulch to prevent soil splash."
    }
}

SEVERITY_COLORS = {
    "none": "green",
    "low": "yellow",
    "medium": "orange",
    "high": "red",
    "critical": "darkred"
}

# --- API Endpoints ---

@app.route('/health', methods=['GET'])
def health_check():
    """Health check endpoint for deployment monitoring."""
    return jsonify({
        "status": "healthy",
        "model_loaded": model is not None,
        "supported_classes": len(CLASS_NAMES)
    })


@app.route('/detect-pest', methods=['POST'])
def detect_pest_endpoint():
    """
    Receives a crop image, runs it through the TF model,
    and returns detailed pest/disease information with treatment guidance.
    """
    if model is None:
        return jsonify({'error': 'Model is not available. Please check server logs.'}), 500

    if 'image' not in request.files:
        return jsonify({'error': 'No image file found in the request. Use key: image'}), 400

    file = request.files['image']

    if file.filename == '':
        return jsonify({'error': 'No file selected.'}), 400

    # Validate file type
    allowed_extensions = {'png', 'jpg', 'jpeg', 'webp'}
    if '.' not in file.filename or file.filename.rsplit('.', 1)[1].lower() not in allowed_extensions:
        return jsonify({'error': 'Invalid file type. Please upload a JPG, PNG, or WEBP image.'}), 400

    try:
        image_bytes = file.read()
    except Exception as e:
        return jsonify({'error': f'Could not read the file: {str(e)}'}), 400

    try:
        img = Image.open(io.BytesIO(image_bytes)).convert('RGB')
        img = img.resize((224, 224))
        img_array = np.array(img) / 255.0
        img_array = np.expand_dims(img_array, axis=0)
        prediction = model.predict(img_array)
    except Exception as e:
        print(f"Error during image processing or prediction: {e}")
        return jsonify({'error': 'Failed to process image. It may be corrupted or unsupported.'}), 500

    confidence = float(np.max(prediction))
    class_index = int(np.argmax(prediction))
    pest_key = CLASS_NAMES[class_index]

    # Get top 3 predictions for transparency
    top3_indices = np.argsort(prediction[0])[::-1][:3]
    top3_predictions = [
        {
            "disease": CLASS_NAMES[i].replace('___', ' - ').replace('_', ' '),
            "confidence": round(float(prediction[0][i]) * 100, 2)
        }
        for i in top3_indices
    ]

    # Fetch from solutions DB
    info = SOLUTIONS_DB.get(pest_key, {
        "solution": "Consult a local agricultural expert for a specific treatment plan for your region.",
        "organic_solution": "Contact your nearest Krishi Vigyan Kendra (KVK) for organic alternatives.",
        "severity": "medium",
        "urgency": "Assess the situation and consult an expert.",
        "prevention": "Regular scouting and maintaining plant health are the best defenses."
    })

    is_healthy = info["severity"] == "none"

    response = {
        "pest_name": pest_key.replace('___', ' - ').replace('_', ' '),
        "raw_class": pest_key,
        "confidence": round(confidence * 100, 2),
        "is_healthy": is_healthy,
        "severity": info["severity"],
        "severity_color": SEVERITY_COLORS.get(info["severity"], "orange"),
        "urgency": info["urgency"],
        "solution": info["solution"],
        "organic_solution": info["organic_solution"],
        "prevention": info["prevention"],
        "top_predictions": top3_predictions,
        "disclaimer": "This is an AI-powered estimate. Always verify with a local agricultural officer before applying treatments."
    }

    return jsonify(response)


@app.route('/classes', methods=['GET'])
def get_classes():
    """Returns all supported crop disease classes."""
    return jsonify({
        "total": len(CLASS_NAMES),
        "classes": [c.replace('___', ' - ').replace('_', ' ') for c in CLASS_NAMES]
    })


# --- Main Execution ---
if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)
