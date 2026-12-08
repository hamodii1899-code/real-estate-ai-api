from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from uuid import uuid4
from typing import List, Union, Optional
import pandas as pd
import numpy as np
import joblib
import logging
from logging.handlers import RotatingFileHandler
from datetime import datetime

# Configure Logging
logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)

console_handler = logging.StreamHandler()
console_formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
console_handler.setFormatter(console_formatter)
logger.addHandler(console_handler)

file_handler = RotatingFileHandler('logs/app.log', maxBytes=10 * 1024 * 1024, backupCount=5)
file_handler.setFormatter(console_formatter)
logger.addHandler(file_handler)

# Load prediction model and assets
try:
    model = joblib.load("models/real_estate_price_model.pkl")
    valid_categories = joblib.load("models/valid_categories.pkl")
    logger.info("✅ Model and categories loaded successfully")
except Exception as e:
    logger.error(f"❌ Failed to load model or categories: {str(e)}")
    raise RuntimeError(f"Failed to load model or categories: {str(e)}")

# Define feature order for prediction
feature_columns = [
    'PriceCategory', 'Type', 'Furnishing', 'CompletionStatus', 'Community', 'City',
    'Size_sqft', 'TotalRooms', 'PropertyAge'
]

# Define city/area tree structure for chatbot
places_tree = {
    "Dubai": {
        "Dubai Hills Estate": {
            "calm": True, "vibrant": False, "pet_friendly": True, "waterfront": False, "eco_friendly": True,
            "community_amenities": True, "public_transport": False, "cultural_proximity": False, "low_noise": True,
            "gated": True, "green_community": True, "family_oriented": True, "far_from_city": True, "low_traffic": True,
            "green_space": True, "international_schools": True, "public_schools": False, "pediatric_hospitals": True,
            "general_hospitals": False, "sea_view": False, "skyline_view": False, "community_view": True,
            "smart_home": True, "balcony": True, "retail_proximity": True, "child_friendly": True,
            "work_from_home": True, "religious_proximity": False, "security": True, "high_yield": False
        },
        "Palm Jumeirah": {
            "calm": False, "vibrant": True, "pet_friendly": False, "waterfront": True, "eco_friendly": False,
            "community_amenities": True, "public_transport": True, "cultural_proximity": False, "low_noise": False,
            "gated": True, "green_community": False, "family_oriented": False, "far_from_city": False, "low_traffic": False,
            "green_space": False, "international_schools": False, "public_schools": False, "pediatric_hospitals": False,
            "general_hospitals": True, "sea_view": True, "skyline_view": True, "community_view": False,
            "smart_home": True, "balcony": True, "retail_proximity": True, "child_friendly": False,
            "work_from_home": True, "religious_proximity": False, "security": True, "high_yield": True
        },
        "Downtown Dubai": {
            "calm": False, "vibrant": True, "pet_friendly": False, "waterfront": False, "eco_friendly": False,
            "community_amenities": True, "public_transport": True, "cultural_proximity": True, "low_noise": False,
            "gated": False, "green_community": False, "family_oriented": False, "far_from_city": False, "low_traffic": False,
            "green_space": False, "international_schools": False, "public_schools": False, "pediatric_hospitals": False,
            "general_hospitals": True, "sea_view": False, "skyline_view": True, "community_view": False,
            "smart_home": True, "balcony": True, "retail_proximity": True, "child_friendly": False,
            "work_from_home": True, "religious_proximity": False, "security": True, "high_yield": True
        },
        "Arabian Ranches 3": {
            "calm": True, "vibrant": False, "pet_friendly": True, "waterfront": False, "eco_friendly": True,
            "community_amenities": True, "public_transport": False, "cultural_proximity": False, "low_noise": True,
            "gated": True, "green_community": True, "family_oriented": True, "far_from_city": True, "low_traffic": True,
            "green_space": True, "international_schools": False, "public_schools": False, "pediatric_hospitals": False,
            "general_hospitals": False, "sea_view": False, "skyline_view": False, "community_view": True,
            "smart_home": True, "balcony": True, "retail_proximity": False, "child_friendly": True,
            "work_from_home": True, "religious_proximity": False, "security": True, "high_yield": False
        }
    },
    "Abu Dhabi": {
        "Yas Island": {
            "calm": False, "vibrant": True, "pet_friendly": True, "waterfront": True, "eco_friendly": False,
            "community_amenities": True, "public_transport": True, "cultural_proximity": True, "low_noise": False,
            "gated": True, "green_community": False, "family_oriented": True, "far_from_city": False, "low_traffic": False,
            "green_space": True, "international_schools": True, "public_schools": False, "pediatric_hospitals": True,
            "general_hospitals": True, "sea_view": True, "skyline_view": False, "community_view": True,
            "smart_home": True, "balcony": True, "retail_proximity": True, "child_friendly": True,
            "work_from_home": True, "religious_proximity": False, "security": True, "high_yield": True
        },
        "Saadiyat Island": {
            "calm": True, "vibrant": False, "pet_friendly": True, "waterfront": True, "eco_friendly": True,
            "community_amenities": True, "public_transport": False, "cultural_proximity": True, "low_noise": True,
            "gated": True, "green_community": True, "family_oriented": True, "far_from_city": True, "low_traffic": True,
            "green_space": True, "international_schools": True, "public_schools": False, "pediatric_hospitals": False,
            "general_hospitals": True, "sea_view": True, "skyline_view": False, "community_view": True,
            "smart_home": True, "balcony": True, "retail_proximity": True, "child_friendly": True,
            "work_from_home": True, "religious_proximity": False, "security": True, "high_yield": False
        },
        "Al Reem Island": {
            "calm": False, "vibrant": True, "pet_friendly": False, "waterfront": True, "eco_friendly": False,
            "community_amenities": True, "public_transport": True, "cultural_proximity": False, "low_noise": False,
            "gated": False, "green_community": False, "family_oriented": False, "far_from_city": False, "low_traffic": False,
            "green_space": False, "international_schools": False, "public_schools": False, "pediatric_hospitals": False,
            "general_hospitals": True, "sea_view": True, "skyline_view": True, "community_view": False,
            "smart_home": True, "balcony": True, "retail_proximity": True, "child_friendly": False,
            "work_from_home": True, "religious_proximity": False, "security": True, "high_yield": True
        }
    }
}

# Pydantic models
class PropertyInput(BaseModel):
    PriceCategory: str = Field(..., description="Price category (e.g., Low, Medium, High)")
    Type: str = Field(..., description="Property type (e.g., Apartment, Villa)")
    Furnishing: str = Field(..., description="Furnishing status (e.g., Furnished, Unfurnished)")
    CompletionStatus: str = Field(..., description="Completion status (e.g., Ready, Off-Plan)")
    Community: str = Field(..., description="Community name (e.g., Downtown)")
    City: str = Field(..., description="City name (e.g., Dubai)")
    Size_sqft: float = Field(..., gt=0, le=100000, description="Square footage, between 0 and 100,000")
    TotalRooms: int = Field(..., ge=1, le=50, description="Total rooms (bedrooms + bathrooms), between 1 and 50")
    PropertyAge: int = Field(..., ge=0, le=100, description="Property age in years, between 0 and 100")

    class Config:
        schema_extra = {
            "example": {
                "PriceCategory": "Medium",
                "Type": "Apartment",
                "Furnishing": "Furnished",
                "CompletionStatus": "Ready",
                "Community": "Downtown",
                "City": "Dubai",
                "Size_sqft": 1200.0,
                "TotalRooms": 3,
                "PropertyAge": 5
            }
        }

class AnswerRequest(BaseModel):
    session_id: str
    answer: Union[str, float, int]

class PlaceRecommendation(BaseModel):
    city: str
    area: str

# Initialize FastAPI app
app = FastAPI(title="Real Estate Assistant API")

# In-memory conversation store for chatbot
conversations = {}

# Chatbot helper functions
def generate_ideal_house_description(answers: dict, recommended_place: dict) -> str:
    city = recommended_place["city"]
    area = recommended_place["area"]
    property_type = answers.get("type", "Villa")
    bedrooms = int(answers.get("bedrooms", 3))
    bathrooms = int(answers.get("bathrooms", 2))
    furnishing = answers.get("furnishing", "No Preference")
    completion_status = answers.get("completion_status", "Ready")
    min_size = int(answers.get("min_size", 2000))
    min_parking = int(answers.get("min_parking", 1))

    description = f"Imagine your dream {property_type.lower()} in the beautiful {area}, {city}. "
    description += f"This {completion_status.lower()} home features {bedrooms} spacious bedrooms and {bathrooms} modern bathrooms, "
    description += f"covering at least {min_size:,} square feet of thoughtfully designed living space. "

    if furnishing != "No Preference":
        description += f"It comes {furnishing.lower()}, ready for you to settle in comfortably. "
    
    if answers.get("location_vibe") == "Calm":
        description += f"Nestled in the tranquil {area}, this home offers a serene escape from the city’s hustle. "
    elif answers.get("location_vibe") == "Vibrant":
        description += f"Located in the lively {area}, this home places you at the heart of urban excitement. "

    if answers.get("prefer_newer") == "Newer":
        description += "Built recently, it incorporates the latest in modern design and technology. "
    
    if answers.get("pet_friendly") == "Yes" and places_tree[city][area]["pet_friendly"]:
        description += "The pet-friendly community welcomes your furry friends with open spaces to explore. "
    
    if answers.get("prefer_waterfront") == "Yes" and places_tree[city][area]["waterfront"]:
        description += "Enjoy stunning waterfront views right from your doorstep. "
    
    if answers.get("eco_friendly") == "Yes" and places_tree[city][area]["eco_friendly"]:
        description += "Designed with sustainability in mind, this eco-friendly home reduces your environmental footprint. "
    
    if answers.get("community_amenities") == "Yes" and places_tree[city][area]["community_amenities"]:
        description += "The community boasts top-notch amenities, including pools, gyms, and lush parks. "
    
    if answers.get("public_transport") == "Yes" and places_tree[city][area]["public_transport"]:
        description += "With excellent public transport links, commuting is a breeze. "
    
    if answers.get("cultural_proximity") == "Yes" and places_tree[city][area]["cultural_proximity"]:
        description += "Proximity to cultural and heritage sites enriches your lifestyle. "
    
    if answers.get("low_noise") == "Yes" and places_tree[city][area]["low_noise"]:
        description += "The quiet surroundings ensure a peaceful living environment. "
    
    if answers.get("prefer_gated") == "Yes" and places_tree[city][area]["gated"]:
        description += "This gated community offers added privacy and security. "
    
    if answers.get("prefer_green_community") == "Yes" and places_tree[city][area]["green_community"]:
        description += "Surrounded by greenery, this home is perfect for nature lovers. "
    
    if answers.get("prefer_family_oriented") == "Yes" and places_tree[city][area]["family_oriented"]:
        description += "The family-oriented neighborhood is ideal for raising children. "
    
    if answers.get("far_from_city") == "Yes" and places_tree[city][area]["far_from_city"]:
        description += "Located away from the city center, it offers a relaxed pace of life. "
    
    if answers.get("low_traffic") == "Yes" and places_tree[city][area]["low_traffic"]:
        description += "Low traffic congestion ensures stress-free travel. "
    
    if answers.get("green_space") == "Yes" and places_tree[city][area]["green_space"]:
        description += "Nearby parks and green spaces provide ample opportunities for outdoor activities. "
    
    if answers.get("prefer_international_schools") == "Yes" and places_tree[city][area]["international_schools"]:
        description += "Top international schools are just a short distance away, perfect for your children’s education. "
    
    if answers.get("prefer_public_schools") == "Yes" and places_tree[city][area]["public_schools"]:
        description += "Access to quality public schools supports your family’s needs. "
    
    if answers.get("prefer_pediatric_hospitals") == "Yes" and places_tree[city][area]["pediatric_hospitals"]:
        description += "Proximity to pediatric hospitals ensures excellent healthcare for your kids. "
    
    if answers.get("prefer_general_hospitals") == "Yes" and places_tree[city][area]["general_hospitals"]:
        description += "Nearby general hospitals provide comprehensive medical care. "
    
    if answers.get("view_preference") in ["Sea", "Skyline", "Community"] and places_tree[city][area][f"{answers['view_preference'].lower()}_view"]:
        description += f"Breathtaking {answers['view_preference'].lower()} views enhance your daily living experience. "
    
    if answers.get("smart_home") == "Yes" and places_tree[city][area]["smart_home"]:
        description += "Equipped with smart home features, this house offers modern convenience at your fingertips. "
    
    if answers.get("prefer_balcony") == "Yes" and places_tree[city][area]["balcony"]:
        description += "A spacious balcony or terrace provides the perfect spot for relaxation. "
    
    if answers.get("retail_proximity") == "Yes" and places_tree[city][area]["retail_proximity"]:
        description += "Close to shopping malls, you’ll have easy access to retail and dining. "
    
    if answers.get("child_friendly") == "Yes" and places_tree[city][area]["child_friendly"]:
        description += "Child-friendly amenities make this home ideal for young families. "
    
    if answers.get("work_from_home") == "Yes" and places_tree[city][area]["work_from_home"]:
        description += "Designed with remote work in mind, it includes a dedicated home office space. "
    
    if answers.get("religious_proximity") == "Yes" and places_tree[city][area]["religious_proximity"]:
        description += "Proximity to religious sites supports your spiritual needs. "
    
    if answers.get("prefer_security") == "Yes" and places_tree[city][area]["security"]:
        description += "Enhanced security features ensure your peace of mind. "
    
    if answers.get("high_rental_yield") == "Yes" and places_tree[city][area]["high_yield"]:
        description += "This location is ideal for investors seeking high rental returns. "
    
    description += f"With {min_parking} parking spaces, this home is crafted to suit your lifestyle perfectly."
    return description

def recommend_place(answers: dict) -> Optional[dict]:
    scores = []
    preferred_city = answers.get("city", None)
    preferred_area = answers.get("area", None)

    for city, areas in places_tree.items():
        for area, attributes in areas.items():
            score = 0
            if city == preferred_city:
                score += 2
            if area == preferred_area:
                score += 2
            if answers.get("location_vibe") == "Calm" and attributes["calm"]:
                score += 1
            elif answers.get("location_vibe") == "Vibrant" and attributes["vibrant"]:
                score += 1
            if answers.get("pet_friendly") == "Yes" and attributes["pet_friendly"]:
                score += 1
            if answers.get("prefer_waterfront") == "Yes" and attributes["waterfront"]:
                score += 1
            if answers.get("eco_friendly") == "Yes" and attributes["eco_friendly"]:
                score += 1
            if answers.get("community_amenities") == "Yes" and attributes["community_amenities"]:
                score += 1
            if answers.get("public_transport") == "Yes" and attributes["public_transport"]:
                score += 1
            if answers.get("cultural_proximity") == "Yes" and attributes["cultural_proximity"]:
                score += 1
            if answers.get("low_noise") == "Yes" and attributes["low_noise"]:
                score += 1
            if answers.get("prefer_gated") == "Yes" and attributes["gated"]:
                score += 1
            if answers.get("prefer_green_community") == "Yes" and attributes["green_community"]:
                score += 1
            if answers.get("prefer_family_oriented") == "Yes" and attributes["family_oriented"]:
                score += 1
            if answers.get("far_from_city") == "Yes" and attributes["far_from_city"]:
                score += 1
            if answers.get("low_traffic") == "Yes" and attributes["low_traffic"]:
                score += 1
            if answers.get("green_space") == "Yes" and attributes["green_space"]:
                score += 1
            if answers.get("prefer_international_schools") == "Yes" and attributes["international_schools"]:
                score += 1
            if answers.get("prefer_public_schools") == "Yes" and attributes["public_schools"]:
                score += 1
            if answers.get("prefer_pediatric_hospitals") == "Yes" and attributes["pediatric_hospitals"]:
                score += 1
            if answers.get("prefer_general_hospitals") == "Yes" and attributes["general_hospitals"]:
                score += 1
            if answers.get("view_preference") in ["Sea", "Skyline", "Community"] and attributes[f"{answers['view_preference'].lower()}_view"]:
                score += 1
            if answers.get("smart_home") == "Yes" and attributes["smart_home"]:
                score += 1
            if answers.get("prefer_balcony") == "Yes" and attributes["balcony"]:
                score += 1
            if answers.get("retail_proximity") == "Yes" and attributes["retail_proximity"]:
                score += 1
            if answers.get("child_friendly") == "Yes" and attributes["child_friendly"]:
                score += 1
            if answers.get("work_from_home") == "Yes" and attributes["work_from_home"]:
                score += 1
            if answers.get("religious_proximity") == "Yes" and attributes["religious_proximity"]:
                score += 1
            if answers.get("prefer_security") == "Yes" and attributes["security"]:
                score += 1
            if answers.get("high_rental_yield") == "Yes" and attributes["high_yield"]:
                score += 1
            scores.append({"city": city, "area": area, "score": score})

    if not scores:
        return None

    recommended = max(scores, key=lambda x: x["score"])
    return recommended if recommended["score"] > 0 else None

# API endpoints
@app.get("/health")
def health_check():
    return {"status": "healthy"}

@app.post("/api/predict/price")
def predict_price(input_data: PropertyInput):
    try:
        input_dict = input_data.dict()

        for field in ['PriceCategory', 'Type', 'Furnishing', 'CompletionStatus', 'Community', 'City']:
            if input_dict[field] not in valid_categories[field]:
                raise HTTPException(
                    status_code=400,
                    detail=f"Invalid {field}: {input_dict[field]}"
                )

        df = pd.DataFrame([input_dict], columns=feature_columns)
        log_prediction = model.predict(df)[0]
        prediction = np.expm1(log_prediction)

        return {
            "predicted_price_aed": round(float(prediction), 2),
            "log_prediction": round(float(log_prediction), 2),
            "input_summary": input_dict
        }
    except Exception as e:
        logger.error(f"Prediction failed: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Server error: {str(e)}")

@app.get("/api/chatbot/start")
async def start_conversation():
    logger.debug("Received request to /api/chatbot/start")
    session_id = str(uuid4())
    logger.debug(f"Generated session_id: {session_id}")
    conversations[session_id] = {
        "answers": {},
        "history": [],
        "current_question": 0
    }
    questions = [
        {"question": "What is your minimum budget (in AED)?", "key": "min_price", "type": "number"},
        {"question": "What is your maximum budget (in AED)?", "key": "max_price", "type": "number"},
        {"question": "Are you looking to buy or rent?", "key": "purpose", "type": "options", "options": ["Buy", "Rent"]},
        {"question": "Which city are you interested in?", "key": "city", "type": "options", "options": ["Dubai", "Abu Dhabi"]},
        {"question": "Which area in the city would you prefer?", "key": "area", "type": "options", "options": lambda answers: sorted(list(places_tree.get(answers.get('city', ''), {}).keys()))},
        {"question": "What type of property are you looking for?", "key": "type", "type": "options", "options": ["Apartment", "Townhouse", "Villa", "Residential Plot"]},
        {"question": "How many bedrooms do you need?", "key": "bedrooms", "type": "options", "options": ["0", "1", "2", "3", "4", "5", "6", "7"]},
        {"question": "How many bathrooms do you need?", "key": "bathrooms", "type": "options", "options": ["0", "1", "2", "3", "4", "5", "6", "7", "8"]},
        {"question": "Do you prefer a furnished or unfurnished property?", "key": "furnishing", "type": "options", "options": ["Furnished", "Unfurnished", "No Preference"]},
        {"question": "Are you looking for a ready property or an off-plan one?", "key": "completion_status", "type": "options", "options": ["Ready", "Off-Plan", "No Preference"]},
        {"question": "Do you prefer a calm, suburban area or a vibrant, urban location?", "key": "location_vibe", "type": "options", "options": ["Calm", "Vibrant", "No Preference"]},
        {"question": "Is proximity to schools and hospitals important?", "key": "near_amenities", "type": "options", "options": ["Yes", "No"]},
        {"question": "What price category are you targeting?", "key": "price_category", "type": "options", "options": ["Average", "Medium", "High", "No Preference"]},
        {"question": "Do you prefer newer properties (built after 2020)?", "key": "prefer_newer", "type": "options", "options": ["Newer", "Any"]},
        {"question": "What is the minimum property size (in square feet)?", "key": "min_size", "type": "number"},
        {"question": "What is the maximum property size (in square feet)?", "key": "max_size", "type": "number"},
        {"question": "How many parking spaces do you need (minimum)?", "key": "min_parking", "type": "options", "options": ["0", "1", "2", "3", "4", "5"]},
        {"question": "Do you require a property with elevators?", "key": "need_elevator", "type": "options", "options": ["Yes", "No"]},
        {"question": "Are you buying for personal residence or investment?", "key": "intent", "type": "options", "options": ["Residence", "Investment"]},
        {"question": "Do you prefer a luxury property?", "key": "prefer_luxury", "type": "options", "options": ["Yes", "No"]},
        {"question": "Do you need a pet-friendly property?", "key": "pet_friendly", "type": "options", "options": ["Yes", "No"]},
        {"question": "Do you prefer a waterfront property?", "key": "prefer_waterfront", "type": "options", "options": ["Yes", "No"]},
        {"question": "Do you prefer an eco-friendly or sustainable property?", "key": "eco_friendly", "type": "options", "options": ["Yes", "No"]},
        {"question": "Do you want access to community amenities like pools, gyms, or parks?", "key": "community_amenities", "type": "options", "options": ["Yes", "No"]},
        {"question": "Is proximity to public transport important?", "key": "public_transport", "type": "options", "options": ["Yes", "No"]},
        {"question": "Do you prefer proximity to cultural or heritage sites?", "key": "cultural_proximity", "type": "options", "options": ["Yes", "No"]},
        {"question": "Do you prefer a low-noise environment?", "key": "low_noise", "type": "options", "options": ["Yes", "No"]},
        {"question": "Do you prefer a gated community?", "key": "prefer_gated", "type": "options", "options": ["Yes", "No"]},
        {"question": "Do you prefer a green community with lots of greenery?", "key": "prefer_green_community", "type": "options", "options": ["Yes", "No"]},
        {"question": "Do you prefer a family-oriented neighborhood?", "key": "prefer_family_oriented", "type": "options", "options": ["Yes", "No"]},
        {"question": "Do you prefer a location far from the city center?", "key": "far_from_city", "type": "options", "options": ["Yes", "No"]},
        {"question": "Do you prefer an area with low traffic congestion?", "key": "low_traffic", "type": "options", "options": ["Yes", "No"]},
        {"question": "Do you want proximity to parks or green spaces?", "key": "green_space", "type": "options", "options": ["Yes", "No"]},
        {"question": "Do you prefer proximity to international schools?", "key": "prefer_international_schools", "type": "options", "options": ["Yes", "No"]},
        {"question": "Do you prefer proximity to public schools?", "key": "prefer_public_schools", "type": "options", "options": ["Yes", "No"]},
        {"question": "Do you prefer proximity to pediatric hospitals?", "key": "prefer_pediatric_hospitals", "type": "options", "options": ["Yes", "No"]},
        {"question": "Do you prefer proximity to general hospitals?", "key": "prefer_general_hospitals", "type": "options", "options": ["Yes", "No"]},
        {"question": "What type of view do you prefer?", "key": "view_preference", "type": "options", "options": ["Sea", "Skyline", "Community", "No Preference"]},
        {"question": "Do you want a property with smart home features?", "key": "smart_home", "type": "options", "options": ["Yes", "No"]},
        {"question": "Do you want a property with a balcony or terrace?", "key": "prefer_balcony", "type": "options", "options": ["Yes", "No"]},
        {"question": "Do you want proximity to shopping malls?", "key": "retail_proximity", "type": "options", "options": ["Yes", "No"]},
        {"question": "Do you need proximity to child-friendly amenities?", "key": "child_friendly", "type": "options", "options": ["Yes", "No"]},
        {"question": "Do you need a property suitable for remote work?", "key": "work_from_home", "type": "options", "options": ["Yes", "No"]},
        {"question": "Do you want proximity to religious sites?", "key": "religious_proximity", "type": "options", "options": ["Yes", "No"]},
        {"question": "Do you prioritize enhanced security features?", "key": "prefer_security", "type": "options", "options": ["Yes", "No"]},
        {"question": "Do you prioritize high rental yield (for investors)?", "key": "high_rental_yield", "type": "options", "options": ["Yes", "No"]}
    ]
    logger.debug(f"First question: {questions[0]}")
    return {
        "session_id": session_id,
        "question": questions[0]["question"],
        "type": questions[0]["type"],
        "options": questions[0]["options"](conversations[session_id]["answers"]) if questions[0].get("options") and callable(questions[0]["options"]) else questions[0].get("options")
    }

@app.post("/api/chatbot/answer")
async def submit_answer(request: AnswerRequest):
    logger.debug(f"Received answer for session_id: {request.session_id}")
    if request.session_id not in conversations:
        raise HTTPException(status_code=400, detail="Invalid or expired session")
    
    session = conversations[request.session_id]
    questions = [
        {"question": "What is your minimum budget (in AED)?", "key": "min_price", "type": "number"},
        {"question": "What is your maximum budget (in AED)?", "key": "max_price", "type": "number"},
        {"question": "Are you looking to buy or rent?", "key": "purpose", "type": "options", "options": ["Buy", "Rent"]},
        {"question": "Which city are you interested in?", "key": "city", "type": "options", "options": ["Dubai", "Abu Dhabi"]},
        {"question": "Which area in the city would you prefer?", "key": "area", "type": "options", "options": lambda answers: sorted(list(places_tree.get(answers.get('city', ''), {}).keys()))},
        {"question": "What type of property are you looking for?", "key": "type", "type": "options", "options": ["Apartment", "Townhouse", "Villa", "Residential Plot"]},
        {"question": "How many bedrooms do you need?", "key": "bedrooms", "type": "options", "options": ["0", "1", "2", "3", "4", "5", "6", "7"]},
        {"question": "How many bathrooms do you need?", "key": "bathrooms", "type": "options", "options": ["0", "1", "2", "3", "4", "5", "6", "7", "8"]},
        {"question": "Do you prefer a furnished or unfurnished property?", "key": "furnishing", "type": "options", "options": ["Furnished", "Unfurnished", "No Preference"]},
        {"question": "Are you looking for a ready property or an off-plan one?", "key": "completion_status", "type": "options", "options": ["Ready", "Off-Plan", "No Preference"]},
        {"question": "Do you prefer a calm, suburban area or a vibrant, urban location?", "key": "location_vibe", "type": "options", "options": ["Calm", "Vibrant", "No Preference"]},
        {"question": "Is proximity to schools and hospitals important?", "key": "near_amenities", "type": "options", "options": ["Yes", "No"]},
        {"question": "What price category are you targeting?", "key": "price_category", "type": "options", "options": ["Average", "Medium", "High", "No Preference"]},
        {"question": "Do you prefer newer properties (built after 2020)?", "key": "prefer_newer", "type": "options", "options": ["Newer", "Any"]},
        {"question": "What is the minimum property size (in square feet)?", "key": "min_size", "type": "number"},
        {"question": "What is the maximum property size (in square feet)?", "key": "max_size", "type": "number"},
        {"question": "How many parking spaces do you need (minimum)?", "key": "min_parking", "type": "options", "options": ["0", "1", "2", "3", "4", "5"]},
        {"question": "Do you require a property with elevators?", "key": "need_elevator", "type": "options", "options": ["Yes", "No"]},
        {"question": "Are you buying for personal residence or investment?", "key": "intent", "type": "options", "options": ["Residence", "Investment"]},
        {"question": "Do you prefer a luxury property?", "key": "prefer_luxury", "type": "options", "options": ["Yes", "No"]},
        {"question": "Do you need a pet-friendly property?", "key": "pet_friendly", "type": "options", "options": ["Yes", "No"]},
        {"question": "Do you prefer a waterfront property?", "key": "prefer_waterfront", "type": "options", "options": ["Yes", "No"]},
        {"question": "Do you prefer an eco-friendly or sustainable property?", "key": "eco_friendly", "type": "options", "options": ["Yes", "No"]},
        {"question": "Do you want access to community amenities like pools, gyms, or parks?", "key": "community_amenities", "type": "options", "options": ["Yes", "No"]},
        {"question": "Is proximity to public transport important?", "key": "public_transport", "type": "options", "options": ["Yes", "No"]},
        {"question": "Do you prefer proximity to cultural or heritage sites?", "key": "cultural_proximity", "type": "options", "options": ["Yes", "No"]},
        {"question": "Do you prefer a low-noise environment?", "key": "low_noise", "type": "options", "options": ["Yes", "No"]},
        {"question": "Do you prefer a gated community?", "key": "prefer_gated", "type": "options", "options": ["Yes", "No"]},
        {"question": "Do you prefer a green community with lots of greenery?", "key": "prefer_green_community", "type": "options", "options": ["Yes", "No"]},
        {"question": "Do you prefer a family-oriented neighborhood?", "key": "prefer_family_oriented", "type": "options", "options": ["Yes", "No"]},
        {"question": "Do you prefer a location far from the city center?", "key": "far_from_city", "type": "options", "options": ["Yes", "No"]},
        {"question": "Do you prefer an area with low traffic congestion?", "key": "low_traffic", "type": "options", "options": ["Yes", "No"]},
        {"question": "Do you want proximity to parks or green spaces?", "key": "green_space", "type": "options", "options": ["Yes", "No"]},
        {"question": "Do you prefer proximity to international schools?", "key": "prefer_international_schools", "type": "options", "options": ["Yes", "No"]},
        {"question": "Do you prefer proximity to public schools?", "key": "prefer_public_schools", "type": "options", "options": ["Yes", "No"]},
        {"question": "Do you prefer proximity to pediatric hospitals?", "key": "prefer_pediatric_hospitals", "type": "options", "options": ["Yes", "No"]},
        {"question": "Do you prefer proximity to general hospitals?", "key": "prefer_general_hospitals", "type": "options", "options": ["Yes", "No"]},
        {"question": "What type of view do you prefer?", "key": "view_preference", "type": "options", "options": ["Sea", "Skyline", "Community", "No Preference"]},
        {"question": "Do you want a property with smart home features?", "key": "smart_home", "type": "options", "options": ["Yes", "No"]},
        {"question": "Do you want a property with a balcony or terrace?", "key": "prefer_balcony", "type": "options", "options": ["Yes", "No"]},
        {"question": "Do you want proximity to shopping malls?", "key": "retail_proximity", "type": "options", "options": ["Yes", "No"]},
        {"question": "Do you need proximity to child-friendly amenities?", "key": "child_friendly", "type": "options", "options": ["Yes", "No"]},
        {"question": "Do you need a property suitable for remote work?", "key": "work_from_home", "type": "options", "options": ["Yes", "No"]},
        {"question": "Do you want proximity to religious sites?", "key": "religious_proximity", "type": "options", "options": ["Yes", "No"]},
        {"question": "Do you prioritize enhanced security features?", "key": "prefer_security", "type": "options", "options": ["Yes", "No"]},
        {"agestion": "Do you prioritize high rental yield (for investors)?", "key": "high_rental_yield", "type": "options", "options": ["Yes", "No"]}
    ]

    current_question = questions[session["current_question"]]
    session["answers"][current_question["key"]] = request.answer if current_question["type"] == "number" else request.answer
    session["history"].append({"question": current_question["question"], "answer": request.answer})
    session["current_question"] += 1

    if session["current_question"] < len(questions):
        next_question = questions[session["current_question"]]
        logger.debug(f"Next question: {next_question}")
        return {
            "question": next_question["question"],
            "type": next_question["type"],
            "options": next_question["options"](session["answers"]) if next_question.get("options") and callable(next_question["options"]) else next_question.get("options")
        }
    else:
        logger.debug("Recommending place based on answers: %s", session["answers"])
        recommended_place = recommend_place(session["answers"])
        description = None
        message = None

        if recommended_place:
            recommendation = PlaceRecommendation(city=recommended_place["city"], area=recommended_place["area"])
            description = generate_ideal_house_description(session["answers"], recommended_place)
            message = f"We recommend {recommended_place['area']}, {recommended_place['city']} as the perfect place for your dream home!"
        else:
            recommendation = None
            message = "Sorry, we couldn't find a place matching your preferences. Try adjusting your answers (e.g., select 'No Preference' for some options)."

        logger.debug(f"Returning recommendation: {recommended_place}, message: {message}")
        return {
            "question": None,
            "type": "recommendation",
            "recommended_place": recommendation,
            "description": description,
            "message": message
        }

@app.get("/api/chatbot/history/{session_id}")
async def get_history(session_id: str):
    logger.debug(f"Fetching history for session_id: {session_id}")
    if session_id not in conversations:
        raise HTTPException(status_code=400, detail="Invalid or expired session")
    return {"history": conversations[session_id]["history"]}
