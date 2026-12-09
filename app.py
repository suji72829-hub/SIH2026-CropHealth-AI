
import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import re
import gc
import html
import time
from functools import lru_cache
from datetime import datetime

import pandas as pd
import requests
import folium
import torch
import gradio as gr

# -------------------- CPU SETTINGS --------------------
torch.set_num_threads(1)
try:
    torch.set_num_interop_threads(1)
except RuntimeError:
    pass

# -------------------- FILES / MODELS --------------------
REPORT_FILE = "sih_crop_health_reports.csv"
FOLLOWUP_FILE = "sih_crop_followup.csv"
FEEDBACK_FILE = "sih_ai_feedback.csv"

DISEASE_MODEL_FILE = "plant_disease_efficientnet_b0.pth"
PEST_MODEL_FILE = "best (1).pt"

language_options = [
    "English", "தமிழ்", "हिन्दी", "తెలుగు", "ಕನ್ನಡ", "മലയാളം",
    "বাংলা", "मराठी", "ગુજરાતી", "ਪੰਜਾਬੀ", "ଓଡ଼ିଆ"
]

classes = [
    'Apple___Apple_scab','Apple___Black_rot','Apple___Cedar_apple_rust',
    'Apple___healthy','Blueberry___healthy',
    'Cherry_(including_sour)___Powdery_mildew',
    'Cherry_(including_sour)___healthy',
    'Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot',
    'Corn_(maize)___Common_rust_','Corn_(maize)___Northern_Leaf_Blight',
    'Corn_(maize)___healthy','Grape___Black_rot','Grape___Esca_(Black_Measles)',
    'Grape___Leaf_blight_(Isariopsis_Leaf_Spot)','Grape___healthy',
    'Orange___Haunglongbing_(Citrus_greening)','Peach___Bacterial_spot',
    'Peach___healthy','Pepper,_bell___Bacterial_spot','Pepper,_bell___healthy',
    'Potato___Early_blight','Potato___Late_blight','Potato___healthy',
    'Raspberry___healthy','Soybean___healthy','Squash___Powdery_mildew',
    'Strawberry___Leaf_scorch','Strawberry___healthy',
    'Tomato___Bacterial_spot','Tomato___Early_blight','Tomato___Late_blight',
    'Tomato___Leaf_Mold','Tomato___Septoria_leaf_spot',
    'Tomato___Spider_mites Two-spotted_spider_mite','Tomato___Target_Spot',
    'Tomato___Tomato_Yellow_Leaf_Curl_Virus','Tomato___Tomato_mosaic_virus',
    'Tomato___healthy'
]

CONFIDENCE_THRESHOLD = 0.70
LAST_ANALYSIS_DATA = {}

# -------------------- MULTILINGUAL TEXT --------------------
LANGUAGE_CODES = {
    "தமிழ்": "ta", "हिन्दी": "hi", "తెలుగు": "te", "ಕನ್ನಡ": "kn",
    "മലയാളം": "ml", "বাংলা": "bn", "मराठी": "mr", "ગુજરાતી": "gu",
    "ਪੰਜਾਬੀ": "pa", "ଓଡ଼ିଆ": "or"
}


@lru_cache(maxsize=1200)
def translate_text(text, language):
    text = str(text or "")

    if language == "English" or not text.strip():
        return text

    try:
        from deep_translator import GoogleTranslator
        return GoogleTranslator(
            source="auto",
            target=LANGUAGE_CODES[language]
        ).translate(text)

    except Exception as exc:
        print("Translation service unavailable:", exc)
        return text


def tr(text, language):
    return translate_text(text, language)


# -------------------- CACHED WEATHER API --------------------
# Current weather and 3-day forecast use the same API response.
# Cache duration: 30 minutes.

@lru_cache(maxsize=128)
def fetch_weather_data(lat, lon, cache_period):
    response = requests.get(
        "https://api.open-meteo.com/v1/forecast",
        params={
            "latitude": lat,
            "longitude": lon,
            "current": "temperature_2m,relative_humidity_2m,rain",
            "daily": "temperature_2m_max,temperature_2m_min,rain_sum",
            "forecast_days": 3,
            "timezone": "auto"
        },
        timeout=12
    )

    response.raise_for_status()
    return response.json()


def get_cached_weather(latitude, longitude):
    lat = round(float(latitude), 4)
    lon = round(float(longitude), 4)

    if not (-90 <= lat <= 90 and -180 <= lon <= 180):
        raise ValueError("Invalid latitude or longitude.")

    cache_period = int(time.time() // 1800)

    return fetch_weather_data(lat, lon, cache_period)


# -------------------- MODEL PREDICTION --------------------
def predict_disease(img):
    from torchvision import models, transforms

    if not os.path.exists(DISEASE_MODEL_FILE):
        raise FileNotFoundError(
            f"Missing model file: {DISEASE_MODEL_FILE}"
        )

    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(
            [0.485, 0.456, 0.406],
            [0.229, 0.224, 0.225]
        )
    ])

    model = models.efficientnet_b0(weights=None)
    model.classifier[1] = torch.nn.Linear(
        model.classifier[1].in_features,
        len(classes)
    )

    state = torch.load(
        DISEASE_MODEL_FILE,
        map_location="cpu",
        weights_only=True
    )

    model.load_state_dict(state)
    model.eval()

    image_tensor = transform(
        img.convert("RGB")
    ).unsqueeze(0)

    with torch.inference_mode():
        probabilities = torch.softmax(
            model(image_tensor),
            dim=1
        )

        confidence, predicted = torch.max(
            probabilities,
            1
        )

        disease_index = int(predicted.item())
        disease_confidence = float(confidence.item())

    del state, image_tensor, probabilities
    del confidence, predicted, model

    gc.collect()

    return disease_index, disease_confidence


def predict_pest(img):
    from ultralytics import YOLO

    if not os.path.exists(PEST_MODEL_FILE):
        raise FileNotFoundError(
            f"Missing model file: {PEST_MODEL_FILE}"
        )

    model = YOLO(PEST_MODEL_FILE)

    results = model.predict(
        source=img,
        imgsz=320,
        conf=0.25,
        max_det=3,
        device="cpu",
        verbose=False
    )

    pest_name = "No pest detected"
    pest_confidence = 0.0

    if (
        results
        and results[0].boxes is not None
        and len(results[0].boxes) > 0
    ):
        boxes = results[0].boxes

        best_index = int(
            torch.argmax(boxes.conf).item()
        )

        pest_confidence = float(
            boxes.conf[best_index].item()
        )

        pest_id = int(
            boxes.cls[best_index].item()
        )

        pest_name = results[0].names[pest_id]

    del results, model
    gc.collect()

    return pest_name, pest_confidence


# -------------------- RISK / ADVISORY --------------------
def get_weather_risk(temperature, humidity, rainfall):
    if humidity >= 80 and rainfall >= 10:
        return "🔴 HIGH RISK"

    if humidity >= 65 or rainfall >= 5:
        return "🟡 MEDIUM RISK"

    return "🟢 LOW RISK"


def calculate_overall_risk(
    disease_confidence,
    pest_confidence,
    weather_risk
):
    score = (
        40 if disease_confidence < 0.70
        else 25 if disease_confidence < 0.85
        else 10
    )

    if pest_confidence > 0:
        score += 30

    score += (
        30 if "HIGH" in weather_risk
        else 20 if "MEDIUM" in weather_risk
        else 5
    )

    if score >= 70:
        risk = "🔴 HIGH CROP RISK"
    elif score >= 40:
        risk = "🟡 MEDIUM CROP RISK"
    else:
        risk = "🟢 LOW CROP RISK"

    return score, risk


def generate_farmer_alert(risk_level, language="English"):
    if "HIGH" in risk_level:
        text = (
            "🚨 FARMER ALERT\n\n"
            "⚠️ High crop risk detected!\n"
            "🔍 Increase crop monitoring immediately.\n"
            "🌱 Inspect affected plants.\n"
            "🔬 Expert validation is recommended.\n"
            "📞 Contact an agricultural expert if symptoms spread."
        )

    elif "MEDIUM" in risk_level:
        text = (
            "⚠️ FARMER ALERT\n\n"
            "🟡 Medium crop risk detected.\n"
            "🌱 Monitor the crop regularly.\n"
            "🔍 Check for disease and pest symptoms.\n"
            "🌦️ Continue monitoring weather conditions."
        )

    else:
        text = (
            "✅ FARMER STATUS\n\n"
            "🟢 Low crop risk detected.\n"
            "🌱 Continue regular crop monitoring "
            "and preventive crop management."
        )

    return tr(text, language)


def generate_advisory(
    disease,
    pest,
    weather_risk,
    language="English"
):
    if "healthy" not in disease.lower():
        disease_text = (
            f"🦠 Disease: {disease}\n"
            "Remove affected plant parts and monitor the crop regularly."
        )
    else:
        disease_text = (
            "🦠 Disease: No major disease indicated.\n"
            "Continue regular crop monitoring."
        )

    if pest != "No pest detected":
        pest_text = (
            f"🐛 Pest: {pest}\n"
            "Inspect affected plants and consider appropriate "
            "integrated pest management."
        )
    else:
        pest_text = (
            "🐛 Pest: No pest detected.\n"
            "Continue regular monitoring."
        )

    if "HIGH" in weather_risk:
        weather_text = (
            "🌦️ Weather: HIGH RISK\n"
            "Increase field monitoring and consider expert validation."
        )
    elif "MEDIUM" in weather_risk:
        weather_text = (
            "🌦️ Weather: MEDIUM RISK\n"
            "Monitor the crop closely during the coming period."
        )
    else:
        weather_text = (
            "🌦️ Weather: LOW RISK\n"
            "Continue preventive crop management."
        )

    advice = (
        "🌱 CROP HEALTH ADVISORY\n\n"
        + "\n\n".join([
            disease_text,
            pest_text,
            weather_text,
            "🛡️ Use only locally registered agricultural products "
            "according to their label and expert advice."
        ])
    )

    return tr(advice, language)


def generate_referral(
    disease_confidence,
    overall_risk,
    language="English"
):
    try:
        confidence = float(disease_confidence)
    except (TypeError, ValueError):
        confidence = 0.0

    if confidence < 0.70:
        text = (
            "🧑‍🔬 EXPERT / LAB REFERRAL\n\n"
            "⚠️ AI diagnosis confidence is low.\n"
            "• Take a clear photo of the affected plant.\n"
            "• Consult an agricultural extension officer.\n"
            "• Submit a plant sample to a laboratory if required.\n"
            "• Do not apply pesticides based only on the AI prediction."
        )

    elif "HIGH" in str(overall_risk).upper():
        text = (
            "🧑‍🔬 EXPERT / LAB REFERRAL\n\n"
            "🔴 High crop risk detected.\n"
            "• Contact an agricultural expert for confirmation.\n"
            "• Consider laboratory testing if the disease is unclear.\n"
            "• Follow expert advice before applying chemical inputs."
        )

    else:
        text = (
            "🧑‍🔬 EXPERT / LAB REFERRAL\n\n"
            "✅ No immediate laboratory referral required.\n"
            "Continue regular crop monitoring, IPM practices "
            "and weather-risk monitoring."
        )

    return tr(text, language)


# -------------------- COMPLETE CROP ANALYSIS --------------------
def complete_analysis(img, language, latitude, longitude):
    global LAST_ANALYSIS_DATA

    LAST_ANALYSIS_DATA = {}

    if img is None:
        msg = tr(
            "⚠️ Please upload a crop image.",
            language
        )

        return (
            msg, "", "", "", "",
            "<p>Location not available.</p>",
            msg
        )

    try:
        disease_index, disease_conf = predict_disease(img)

        disease = (
            classes[disease_index]
            if 0 <= disease_index < len(classes)
            else "Unknown"
        )

        validation = (
            "✅ Prediction confidence acceptable."
            if disease_conf >= CONFIDENCE_THRESHOLD
            else "⚠️ Uncertain prediction. Expert validation recommended."
        )

        pest_name = "No pest detected"
        pest_conf = 0.0

        try:
            pest_image = img.convert("RGB").copy()
            pest_image.thumbnail((640, 640))

            pest_name, pest_conf = predict_pest(pest_image)

            del pest_image

        except Exception as exc:
            print("Pest detection error:", exc)
            validation += "\n⚠️ Pest detection unavailable."

        temperature = 0.0
        humidity = 0.0
        rainfall = 0.0

        weather_risk = "⚠️ Weather unavailable"

        lat = None
        lon = None

        try:
            lat = float(latitude)
            lon = float(longitude)

            weather_data = get_cached_weather(lat, lon)

            current = weather_data.get("current", {})

            temperature = float(
                current.get("temperature_2m", 0) or 0
            )

            humidity = float(
                current.get("relative_humidity_2m", 0) or 0
            )

            rainfall = float(
                current.get("rain", 0) or 0
            )

            weather_risk = get_weather_risk(
                temperature,
                humidity,
                rainfall
            )

        except requests.exceptions.HTTPError as exc:
            print("Weather HTTP error:", repr(exc))

        except Exception as exc:
            print("Weather error:", repr(exc))

        risk_score, risk_level = calculate_overall_risk(
            disease_conf,
            pest_conf,
            weather_risk
        )

        LAST_ANALYSIS_DATA = {
            "Latitude": lat,
            "Longitude": lon,
            "Language": language,
            "Disease": disease,
            "Disease_Confidence": disease_conf,
            "Pest": pest_name,
            "Pest_Confidence": pest_conf,
            "Temperature_C": temperature,
            "Humidity_Percent": humidity,
            "Rainfall_mm": rainfall,
            "Weather_Risk": weather_risk,
            "Risk_Score": risk_score,
            "Risk_Level": risk_level
        }

        farmer_alert = generate_farmer_alert(
            risk_level,
            language
        )

        advisory = generate_advisory(
            disease,
            pest_name,
            weather_risk,
            language
        )

        if lat is not None and lon is not None:
            farmer_map = folium.Map(
                location=[lat, lon],
                zoom_start=13
            )

            folium.Marker(
                [lat, lon],
                popup="Farmer Field Location",
                tooltip="Farmer Location"
            ).add_to(farmer_map)

            map_html = farmer_map._repr_html_()

        else:
            map_html = (
                "<p>📍 Location map unavailable. "
                "Enter valid coordinates or allow location access.</p>"
            )

        analysis = f"""🌱 CROP HEALTH ANALYSIS

🦠 Disease:
{disease.replace('_', ' ')}

📊 Disease Confidence:
{disease_conf * 100:.2f}%

🐛 Pest:
{pest_name}

📊 Pest Confidence:
{pest_conf * 100:.2f}%

🌦️ LIVE WEATHER
🌡️ Temperature: {temperature:.1f} °C
💧 Humidity: {humidity:.1f} %
🌧️ Rainfall: {rainfall:.1f} mm

⚠️ Weather Risk:
{weather_risk}

📊 OVERALL CROP RISK
Risk Score: {risk_score}/100
Risk Level: {risk_level}

📍 FARMER LOCATION
Latitude: {lat if lat is not None else 'Unavailable'}
Longitude: {lon if lon is not None else 'Unavailable'}
"""

        analysis = tr(analysis, language)
        validation = tr(validation, language)

        status = tr(
            "✅ Analysis completed successfully.",
            language
        )

        risk_output = tr(
            f"{risk_level}\nRisk Score: {risk_score}/100",
            language
        )

        return (
            analysis,
            advisory,
            validation,
            farmer_alert,
            risk_output,
            map_html,
            status
        )

    except Exception as exc:
        print("Complete analysis error:", repr(exc))

        msg = tr(
            f"❌ Analysis failed: {exc}",
            language
        )

        return (
            msg, "", "", "", "", "",
            tr("❌ Analysis failed.", language)
        )


# -------------------- WEATHER FORECAST --------------------
def get_location_weather_forecast(
    latitude,
    longitude,
    language="English"
):
    try:
        weather_data = get_cached_weather(
            latitude,
            longitude
        )

        daily = weather_data.get("daily", {})

        if not daily or not daily.get("time"):
            return tr(
                "⚠️ Weather forecast data is unavailable.",
                language
            )

        lines = ["🌦️ 3-DAY WEATHER FORECAST"]

        for i, date in enumerate(daily["time"]):
            lines.append(
                f"📅 {date}\n"
                f"🌡️ Max: {daily['temperature_2m_max'][i]} °C\n"
                f"🌡️ Min: {daily['temperature_2m_min'][i]} °C\n"
                f"🌧️ Rainfall: {daily['rain_sum'][i]} mm"
            )

        return tr(
            "\n\n".join(lines),
            language
        )

    except requests.exceptions.HTTPError as exc:
        if (
            exc.response is not None
            and exc.response.status_code == 429
        ):
            return (
                "⚠️ Weather service is temporarily busy "
                "due to too many requests. Please try again later."
            )

        print("Forecast HTTP error:", repr(exc))

        return tr(
            "⚠️ Weather forecast temporarily unavailable.",
            language
        )

    except Exception as exc:
        print("Forecast error:", repr(exc))

        return tr(
            "⚠️ Weather forecast unavailable. "
            "Please check your location.",
            language
        )


# -------------------- IPM DATABASE --------------------
IPM_DATABASE = {
    "Early blight": {
        "ipm": [
            "Remove infected leaves and destroy them safely.",
            "Avoid overhead irrigation.",
            "Maintain proper spacing.",
            "Rotate crops where possible."
        ],
        "safe_input": [
            "Use approved fungicides only according to the product label.",
            "Consider suitable biological controls such as Trichoderma.",
            "Follow the recommended dose and waiting period."
        ]
    },

    "Late blight": {
        "ipm": [
            "Remove severely infected plant parts.",
            "Avoid prolonged leaf wetness.",
            "Improve field ventilation.",
            "Monitor closely during wet weather."
        ],
        "safe_input": [
            "Use a locally approved fungicide when required.",
            "Follow label dosage and pre-harvest interval."
        ]
    },

    "Powdery mildew": {
        "ipm": [
            "Remove heavily infected leaves.",
            "Improve air circulation.",
            "Avoid excessive nitrogen application.",
            "Monitor new growth."
        ],
        "safe_input": [
            "Use approved crop-specific fungicides when appropriate.",
            "Follow the product label."
        ]
    },

    "Rice blast": {
        "ipm": [
            "Use healthy and disease-free seed.",
            "Avoid excessive nitrogen fertilizer.",
            "Maintain balanced irrigation.",
            "Remove severely affected plant material."
        ],
        "safe_input": [
            "Use locally approved rice-blast management products when necessary.",
            "Follow label dosage and pre-harvest interval."
        ]
    }
}


def get_ipm_recommendation(
    disease_name,
    language="English"
):
    normalized = str(disease_name).lower().replace("_", " ")

    matched_key = next(
        (
            key for key in IPM_DATABASE
            if key.lower() in normalized
        ),
        None
    )

    if matched_key is None:
        text = (
            "🌱 IPM RECOMMENDATION\n\n"
            "• Monitor the crop regularly.\n"
            "• Remove severely infected plant parts if appropriate.\n"
            "• Maintain field hygiene and proper spacing.\n"
            "• Avoid unnecessary pesticide application.\n\n"
            "🛡️ SAFE INPUT\n"
            "Use only locally registered agricultural products "
            "according to the label and expert recommendation."
        )

    else:
        data = IPM_DATABASE[matched_key]

        text = (
            f"🌱 IPM RECOMMENDATION — {matched_key}\n\n"
        )

        text += "\n".join(
            "• " + item
            for item in data["ipm"]
        )

        text += "\n\n🛡️ SAFE INPUT RECOMMENDATION\n\n"

        text += "\n".join(
            "• " + item
            for item in data["safe_input"]
        )

    return tr(text, language)


def extract_disease_for_ipm(
    analysis_text,
    language="English"
):
    text = str(analysis_text).lower().replace("_", " ")

    for disease in IPM_DATABASE:
        if disease.lower() in text:
            return get_ipm_recommendation(
                disease,
                language
            )

    return get_ipm_recommendation(
        "Unknown",
        language
    )


# -------------------- CSV / REPORT HELPERS --------------------
REPORT_COLUMNS = [
    "Latitude", "Longitude", "Language", "Disease",
    "Disease_Confidence", "Pest", "Pest_Confidence",
    "Temperature_C", "Humidity_Percent", "Rainfall_mm",
    "Weather_Risk", "Risk_Score", "Risk_Level",
    "Expert_Validation", "Farmer_Alert", "Advisory"
]

FOLLOWUP_COLUMNS = [
    "Followup_Date", "Report_Number", "Disease",
    "Disease_Confidence", "Original_Risk_Level",
    "Original_Risk_Score", "Latitude", "Longitude",
    "Language", "Current_Crop_Condition",
    "Farmer_Observation", "Followup_Feedback"
]

FEEDBACK_COLUMNS = [
    "Date", "Predicted Disease", "Field Confirmed",
    "Actual Disease", "Farmer Note"
]


def read_csv_safely(path, columns=None):
    if not os.path.exists(path):
        return pd.DataFrame(columns=columns or [])

    try:
        df = pd.read_csv(path)

        if columns:
            for col in columns:
                if col not in df.columns:
                    df[col] = ""

        return df

    except pd.errors.EmptyDataError:
        return pd.DataFrame(columns=columns or [])

    except Exception as exc:
        print(f"Could not read {path}:", exc)
        return pd.DataFrame(columns=columns or [])


def get_reports():
    return read_csv_safely(
        REPORT_FILE,
        REPORT_COLUMNS
    )


def get_report_by_number(report_number):
    df = get_reports()

    if df.empty:
        raise ValueError(
            "No previous reports are available."
        )

    try:
        number = int(report_number)

    except (TypeError, ValueError):
        raise ValueError(
            "Enter a valid report number."
        )

    if number < 1 or number > len(df):
        raise ValueError(
            f"Report {number} does not exist. "
            f"Available reports: 1 to {len(df)}."
        )

    return df.iloc[number - 1]


def connected_analysis(
    img,
    language,
    latitude,
    longitude
):
    result = complete_analysis(
        img,
        language,
        latitude,
        longitude
    )

    if not LAST_ANALYSIS_DATA:
        return result

    data = LAST_ANALYSIS_DATA.copy()

    new_report = pd.DataFrame([{
        **data,
        "Expert_Validation": result[2],
        "Farmer_Alert": result[3],
        "Advisory": result[1]
    }])

    old_reports = get_reports()

    all_reports = pd.concat(
        [old_reports, new_report],
        ignore_index=True
    )

    all_reports.to_csv(
        REPORT_FILE,
        index=False
    )

    return result


# -------------------- FOLLOW-UP / FEEDBACK --------------------
def load_previous_report(report_number):
    try:
        row = get_report_by_number(report_number)

        return (
            str(row.get("Disease", "")),
            str(row.get("Disease_Confidence", "")),
            str(row.get("Risk_Level", "")),
            str(row.get("Risk_Score", "")),
            str(row.get("Latitude", "")),
            str(row.get("Longitude", "")),
            str(row.get("Language", ""))
        )

    except Exception as exc:
        return (
            f"Error: {exc}",
            "", "", "", "", "", ""
        )


# -------------------- FIELD CONFIRMATION REPORT LOADER --------------------
# This function displays the AI prediction before field confirmation.

def load_confirmation_report(report_number):
    try:
        row = get_report_by_number(report_number)

        disease = str(
            row.get("Disease", "Unknown")
        )

        confidence_value = row.get(
            "Disease_Confidence",
            0
        )

        try:
            confidence = float(confidence_value)

            if pd.isna(confidence):
                confidence = 0.0

        except (TypeError, ValueError):
            confidence = 0.0

        disease_display = disease.replace("_", " ")

        confidence_display = (
            f"{confidence * 100:.2f}%"
        )

        return (
            disease_display,
            confidence_display
        )

    except Exception as exc:
        return (
            f"Error: {exc}",
            ""
        )


def generate_followup_feedback(
    condition,
    language="English"
):
    messages = {
        "Improving": (
            "🟢 FOLLOW-UP STATUS\n\n"
            "Crop condition is improving.\n"
            "• Continue the advised IPM practices.\n"
            "• Continue weather-risk monitoring.\n"
            "• Observe the crop regularly."
        ),

        "No Change": (
            "🟡 FOLLOW-UP STATUS\n\n"
            "No significant change has been reported.\n"
            "• Continue monitoring the crop.\n"
            "• Follow the existing advisory.\n"
            "• Reassess after further observation."
        ),

        "Worsening": (
            "🔴 FOLLOW-UP STATUS\n\n"
            "Crop condition is worsening.\n"
            "• Contact an agricultural expert.\n"
            "• Consider laboratory confirmation if required.\n"
            "• Avoid additional pesticides without proper guidance."
        ),

        "Recovered": (
            "✅ FOLLOW-UP STATUS\n\n"
            "Crop recovery has been reported.\n"
            "• Continue regular crop monitoring.\n"
            "• Maintain field hygiene.\n"
            "• Record the recovery."
        )
    }

    return tr(
        messages.get(
            condition,
            "Select the current crop condition."
        ),
        language
    )


def save_followup_with_feedback(
    report_number,
    condition,
    observation
):
    try:
        row = get_report_by_number(
            report_number
        )

        language = str(
            row.get("Language", "English")
        )

        feedback = generate_followup_feedback(
            condition,
            language
        )

        record = {
            "Followup_Date": datetime.now().strftime(
                "%Y-%m-%d %H:%M:%S"
            ),

            "Report_Number": int(report_number),

            "Disease": row.get("Disease", ""),

            "Disease_Confidence": row.get(
                "Disease_Confidence", ""
            ),

            "Original_Risk_Level": row.get(
                "Risk_Level", ""
            ),

            "Original_Risk_Score": row.get(
                "Risk_Score", ""
            ),

            "Latitude": row.get("Latitude", ""),

            "Longitude": row.get("Longitude", ""),

            "Language": language,

            "Current_Crop_Condition": condition,

            "Farmer_Observation": observation,

            "Followup_Feedback": feedback
        }

        old_df = read_csv_safely(
            FOLLOWUP_FILE,
            FOLLOWUP_COLUMNS
        )

        new_df = pd.concat(
            [old_df, pd.DataFrame([record])],
            ignore_index=True
        )

        new_df.to_csv(
            FOLLOWUP_FILE,
            index=False
        )

        return feedback

    except Exception as exc:
        return f"⚠️ Error: {exc}"


def load_followup_history():
    return read_csv_safely(
        FOLLOWUP_FILE,
        FOLLOWUP_COLUMNS
    )


def save_ai_feedback(
    predicted_disease,
    field_confirmed,
    actual_disease="",
    farmer_note=""
):
    record = {
        "Date": datetime.now().strftime(
            "%Y-%m-%d %H:%M:%S"
        ),

        "Predicted Disease": predicted_disease,

        "Field Confirmed": field_confirmed,

        "Actual Disease": actual_disease,

        "Farmer Note": farmer_note
    }

    old_df = read_csv_safely(
        FEEDBACK_FILE,
        FEEDBACK_COLUMNS
    )

    pd.concat(
        [old_df, pd.DataFrame([record])],
        ignore_index=True
    ).to_csv(
        FEEDBACK_FILE,
        index=False
    )

    return (
        "✅ Field confirmation saved for AI improvement."
    )


def record_followup_confirmation(
    report_number,
    field_confirmed,
    actual_disease="",
    farmer_note=""
):
    try:
        row = get_report_by_number(
            report_number
        )

        if not field_confirmed:
            return "⚠️ Please select the field confirmation status."

        return save_ai_feedback(
            predicted_disease=row.get(
                "Disease",
                "Unknown"
            ),

            field_confirmed=field_confirmed,

            actual_disease=actual_disease,

            farmer_note=farmer_note
        )

    except Exception as exc:
        return f"⚠️ Error: {exc}"


def load_ai_feedback():
    return read_csv_safely(
        FEEDBACK_FILE,
        FEEDBACK_COLUMNS
    )


# -------------------- OFFICER DASHBOARD --------------------
def officer_dashboard():
    df = get_reports()

    if df.empty:
        return (
            "## 📊 Agriculture Officer Dashboard\n\n"
            "⚠️ No farmer reports available.",
            pd.DataFrame(),
            "<p>📍 No location data available.</p>"
        )

    for col in [
        "Risk_Level", "Disease", "Pest",
        "Latitude", "Longitude"
    ]:
        if col not in df.columns:
            df[col] = ""

    total = len(df)

    high = df["Risk_Level"].astype(str).str.contains(
        "HIGH",
        case=False,
        na=False
    ).sum()

    medium = df["Risk_Level"].astype(str).str.contains(
        "MEDIUM",
        case=False,
        na=False
    ).sum()

    low = df["Risk_Level"].astype(str).str.contains(
        "LOW",
        case=False,
        na=False
    ).sum()

    disease_counts = df["Disease"].value_counts()

    most_disease = (
        disease_counts.index[0]
        if not disease_counts.empty
        else "None"
    )

    map_df = df.copy()

    map_df["Latitude"] = pd.to_numeric(
        map_df["Latitude"],
        errors="coerce"
    )

    map_df["Longitude"] = pd.to_numeric(
        map_df["Longitude"],
        errors="coerce"
    )

    map_df = map_df.dropna(
        subset=["Latitude", "Longitude"]
    ).copy()

    map_df = map_df[
        map_df["Latitude"].between(-90, 90)
        & map_df["Longitude"].between(-180, 180)
    ]

    hotspot_count = 0

    map_df["Hotspot_ID"] = -1

    if len(map_df) >= 2:
        try:
            from sklearn.cluster import DBSCAN

            coords = map_df[
                ["Latitude", "Longitude"]
            ].values

            labels = DBSCAN(
                eps=0.02,
                min_samples=2
            ).fit(coords).labels_

            map_df["Hotspot_ID"] = labels

            hotspot_count = len(
                set(labels) - {-1}
            )

        except Exception as exc:
            print(
                "Hotspot clustering unavailable:",
                exc
            )

    officer_map = folium.Map(
        location=[11.3410, 77.7172],
        zoom_start=7
    )

    for _, row in map_df.iterrows():
        folium.Marker(
            [
                float(row["Latitude"]),
                float(row["Longitude"])
            ],

            popup=(
                f"Disease: {html.escape(str(row['Disease']))}<br>"
                f"Risk: {html.escape(str(row['Risk_Level']))}<br>"
                f"Pest: {html.escape(str(row['Pest']))}"
            )

        ).add_to(officer_map)

    summary = f"""## 📊 Agriculture Officer Dashboard

**Total Farmer Reports:** {total}

🔴 **High Risk:** {high}

🟡 **Medium Risk:** {medium}

🟢 **Low Risk:** {low}

🦠 **Most Reported Disease:** {most_disease}

📍 **Detected Hotspots:** {hotspot_count}
"""

    return (
        summary,
        df,
        officer_map._repr_html_()
    )


# -------------------- LOCATION BROWSER SCRIPT --------------------
location_js = """
async () => {
    return await new Promise((resolve) => {
        if (!navigator.geolocation) {
            alert("Location is not supported by this browser.");
            resolve(["", ""]);
            return;
        }

        navigator.geolocation.getCurrentPosition(
            (position) => resolve([
                position.coords.latitude.toFixed(6),
                position.coords.longitude.toFixed(6)
            ]),

            () => {
                alert("Location permission denied. Enter coordinates manually.");
                resolve(["", ""]);
            },

            {
                enableHighAccuracy: true,
                timeout: 10000
            }
        );
    });
}
"""


# -------------------- UI LANGUAGE UPDATE --------------------
def update_language(language):
    labels = [
        "Preferred Language",
        "Upload Crop Image",
        "Latitude",
        "Longitude",
        "Allow My Location",
        "Analyze Crop",
        "AI Analysis",
        "Farmer Advisory",
        "Expert Validation",
        "Farmer Alert",
        "Overall Crop Risk",
        "Farmer Location",
        "System Status",
        "Get 3-Day Forecast",
        "IPM & Safe Input Recommendation",
        "Get IPM Recommendation",
        "Check Referral Requirement",
        "Report Number",
        "Load Previous Report",
        "Previous Disease",
        "Disease Confidence",
        "Original Risk Level",
        "Original Risk Score",
        "Current Crop Condition",
        "Farmer Observation",
        "Save Follow-Up",
        "Was the AI Prediction Confirmed?",
        "Actual Disease",
        "Farmer / Expert Note",
        "Save Field Confirmation",
        "Load Follow-Up History",
        "Load AI Feedback",
        "Refresh Officer Dashboard"
    ]

    return [
        tr(label, language)
        for label in labels
    ]


# -------------------- REFERRAL CALLBACK --------------------
def referral_from_display(
    analysis_text,
    risk_text,
    language
):
    confidence = LAST_ANALYSIS_DATA.get(
        "Disease_Confidence",
        0.0
    )

    risk_level = LAST_ANALYSIS_DATA.get(
        "Risk_Level",
        risk_text
    )

    return generate_referral(
        confidence,
        risk_level,
        language
    )


# -------------------- GRADIO APP --------------------
with gr.Blocks(
    title="SIH Crop Health Management System"
) as app:

    gr.Markdown(
        "# 🌾 AI-Powered Crop Disease & Pest Management System\n\n"
        "### Early Detection • Pest Detection • Weather Risk • Farmer Advisory"
    )

    with gr.Tabs():

        # -------------------- FARMER DASHBOARD --------------------
        with gr.Tab("👨‍🌾 Farmer Dashboard"):

            gr.Markdown(
                "## 🌱 Farmer Crop Health Analysis\n"
                "Upload a crop image and allow location access. "
                "The system analyses disease, pest, weather risk "
                "and provides an agricultural advisory."
            )

            with gr.Row():

                with gr.Column():

                    farmer_language = gr.Dropdown(
                        choices=language_options,
                        value="English",
                        label="🌐 Preferred Language"
                    )

                    crop_image = gr.Image(
                        type="pil",
                        label="📷 Upload Crop Image"
                    )

                with gr.Column():

                    latitude = gr.Textbox(
                        label="📍 Latitude"
                    )

                    longitude = gr.Textbox(
                        label="📍 Longitude"
                    )

                    location_button = gr.Button(
                        "📍 Allow My Location"
                    )

                    location_button.click(
                        fn=None,
                        inputs=[],
                        outputs=[
                            latitude,
                            longitude
                        ],
                        js=location_js
                    )

            analyze_button = gr.Button(
                "🔍 Analyze Crop",
                variant="primary"
            )

            analysis_output = gr.Markdown(
                label="🦠 AI Analysis"
            )

            advisory_output = gr.Markdown(
                label="🌱 Farmer Advisory"
            )

            validation_output = gr.Markdown(
                label="🧑‍🔬 Expert Validation"
            )

            alert_output = gr.Markdown(
                label="🚨 Farmer Alert"
            )

            risk_output = gr.Markdown(
                label="⚠️ Overall Crop Risk"
            )

            map_output = gr.HTML(
                label="📍 Farmer Location"
            )

            status_output = gr.Markdown(
                label="📊 System Status"
            )

            analyze_button.click(
                fn=connected_analysis,

                inputs=[
                    crop_image,
                    farmer_language,
                    latitude,
                    longitude
                ],

                outputs=[
                    analysis_output,
                    advisory_output,
                    validation_output,
                    alert_output,
                    risk_output,
                    map_output,
                    status_output
                ],

                concurrency_limit=1
            )

            gr.Markdown(
                "---\n## 🌦️ 3-Day Weather Forecast"
            )

            forecast_button = gr.Button(
                "🌦️ Get 3-Day Forecast"
            )

            forecast_output = gr.Markdown()

            forecast_button.click(
                fn=get_location_weather_forecast,

                inputs=[
                    latitude,
                    longitude,
                    farmer_language
                ],

                outputs=forecast_output
            )

            gr.Markdown(
                "---\n## 🌱 IPM & Safe Input Recommendation"
            )

            ipm_button = gr.Button(
                "🌱 Get IPM Recommendation"
            )

            ipm_output = gr.Markdown()

            ipm_button.click(
                fn=extract_disease_for_ipm,

                inputs=[
                    analysis_output,
                    farmer_language
                ],

                outputs=ipm_output
            )

            gr.Markdown(
                "---\n## 🧑‍🔬 Expert / Laboratory Referral"
            )

            referral_button = gr.Button(
                "🧑‍🔬 Check Referral Requirement"
            )

            referral_output = gr.Markdown()

            referral_button.click(
                fn=referral_from_display,

                inputs=[
                    analysis_output,
                    risk_output,
                    farmer_language
                ],

                outputs=referral_output
            )


        # -------------------- OFFICER DASHBOARD --------------------
        with gr.Tab("📊 Officer Dashboard"):

            gr.Markdown(
                "## 📊 Agriculture Officer Dashboard\n"
                "Monitor farmer reports, crop risks and geographical hotspots."
            )

            officer_summary = gr.Markdown()

            officer_table = gr.Dataframe(
                label="📋 Farmer Reports",
                interactive=False
            )

            officer_map = gr.HTML(
                label="📍 Crop Risk Hotspot Map"
            )

            refresh_officer = gr.Button(
                "🔄 Refresh Officer Dashboard",
                variant="primary"
            )

            refresh_officer.click(
                fn=officer_dashboard,
                inputs=[],
                outputs=[
                    officer_summary,
                    officer_table,
                    officer_map
                ]
            )


        # -------------------- FOLLOW-UP MONITORING --------------------
        with gr.Tab("🔄 Follow-Up Monitoring"):

            gr.Markdown(
                "## 🔄 Farmer Follow-Up Monitoring\n"
                "Select a previous farmer report and record "
                "the current crop condition."
            )

            followup_report_number = gr.Textbox(
                label="📄 Report Number",
                placeholder="Example: 1"
            )

            load_report_button = gr.Button(
                "🔍 Load Previous Report"
            )

            previous_disease = gr.Textbox(
                label="🦠 Previous Disease",
                interactive=False
            )

            previous_confidence = gr.Textbox(
                label="📊 Disease Confidence",
                interactive=False
            )

            previous_risk = gr.Textbox(
                label="⚠️ Original Risk Level",
                interactive=False
            )

            previous_score = gr.Textbox(
                label="📊 Original Risk Score",
                interactive=False
            )

            previous_latitude = gr.Textbox(
                label="📍 Latitude",
                interactive=False
            )

            previous_longitude = gr.Textbox(
                label="📍 Longitude",
                interactive=False
            )

            previous_language = gr.Textbox(
                label="🌐 Language",
                interactive=False
            )

            load_report_button.click(
                fn=load_previous_report,

                inputs=followup_report_number,

                outputs=[
                    previous_disease,
                    previous_confidence,
                    previous_risk,
                    previous_score,
                    previous_latitude,
                    previous_longitude,
                    previous_language
                ]
            )

            followup_condition = gr.Dropdown(
                choices=[
                    "Improving",
                    "No Change",
                    "Worsening",
                    "Recovered"
                ],

                label="🌱 Current Crop Condition"
            )

            followup_observation = gr.Textbox(
                label="📝 Farmer Observation",
                placeholder="Describe the current crop condition..."
            )

            followup_button = gr.Button(
                "💾 Save Follow-Up",
                variant="primary"
            )

            followup_result = gr.Markdown()

            followup_button.click(
                fn=save_followup_with_feedback,

                inputs=[
                    followup_report_number,
                    followup_condition,
                    followup_observation
                ],

                outputs=followup_result
            )


        # -------------------- FIELD CONFIRMATION --------------------
        with gr.Tab("✅ Field Confirmation"):

            gr.Markdown(
                "## ✅ Field Confirmation\n"
                "Verify the AI-predicted disease based on actual "
                "field observations."
            )

            confirmation_report_number = gr.Textbox(
                label="📄 Report Number",
                placeholder="Enter farmer report number"
            )

            load_confirmation_button = gr.Button(
                "🔍 Load AI Prediction"
            )

            predicted_disease_display = gr.Textbox(
                label="🦠 AI-Predicted Disease",
                interactive=False
            )

            predicted_confidence_display = gr.Textbox(
                label="📊 AI Confidence",
                interactive=False
            )

            load_confirmation_button.click(
                fn=load_confirmation_report,

                inputs=[
                    confirmation_report_number
                ],

                outputs=[
                    predicted_disease_display,
                    predicted_confidence_display
                ]
            )

            field_confirmed = gr.Dropdown(
                choices=[
                    "Yes",
                    "No",
                    "Uncertain"
                ],

                label="🔍 Was the AI Prediction Confirmed?"
            )

            actual_disease = gr.Textbox(
                label="🦠 Actual Disease (if different or known)",
                placeholder="Enter actual disease if AI prediction is incorrect"
            )

            farmer_note = gr.Textbox(
                label="📝 Farmer / Expert Note",
                placeholder="Enter field observations (optional)"
            )

            confirmation_button = gr.Button(
                "💾 Save Field Confirmation",
                variant="primary"
            )

            confirmation_result = gr.Markdown()

            confirmation_button.click(
                fn=record_followup_confirmation,

                inputs=[
                    confirmation_report_number,
                    field_confirmed,
                    actual_disease,
                    farmer_note
                ],

                outputs=confirmation_result
            )


        # -------------------- FOLLOW-UP HISTORY --------------------
        with gr.Tab("📚 Follow-Up History"):

            gr.Markdown(
                "## 📚 Follow-Up History"
            )

            history_button = gr.Button(
                "🔄 Load Follow-Up History"
            )

            history_output = gr.Dataframe(
                interactive=False
            )

            history_button.click(
                fn=load_followup_history,
                inputs=[],
                outputs=history_output
            )


        # -------------------- AI FEEDBACK --------------------
        with gr.Tab("🤖 AI Feedback"):

            gr.Markdown(
                "## 🤖 AI Field Confirmation Records\n"
                "These records are stored for future model improvement."
            )

            feedback_button = gr.Button(
                "🔄 Load AI Feedback"
            )

            feedback_output = gr.Dataframe(
                interactive=False
            )

            feedback_button.click(
                fn=load_ai_feedback,
                inputs=[],
                outputs=feedback_output
            )


    gr.Markdown(
        "---\n"
        "**Language note:** Analysis/advisory outputs are translated "
        "using an online translation service. If that service is "
        "unavailable, text falls back to English. Tab captions and "
        "some static headings remain in English."
    )


# -------------------- RENDER --------------------
PORT = int(os.environ.get("PORT", 10000))

app.queue(
    default_concurrency_limit=1
)

app.launch(
    server_name="0.0.0.0",
    server_port=PORT,
    share=False
)
