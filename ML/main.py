# main.py - FastAPI Application
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, validator
from typing import Optional, List
from train_model import CarRecommendationSystem
import uvicorn

# Initialize FastAPI app
app = FastAPI(
    title="Car Recommendation API",
    description="ML-powered car recommendation system for Indian market",
    version="1.0.0"
)

# Add CORS middleware for .NET MVC integration
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Configure this for production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load the trained model
recommender = CarRecommendationSystem()
try:
    recommender.load_model('car_recommendation_model_fixed.pkl')
    print("✓ Model loaded successfully")
except FileNotFoundError:
    print("✗ Model file not found. Please train the model first.")
    print("Run: python car_recommendation_model.py")


# Request models
class CarRequirements(BaseModel):
    """User requirements for car recommendation"""
    # Mandatory fields
    year: int = Field(..., ge=2018, le=2025, description="Minimum manufacturing year")
    fuel_type: str = Field(..., description="Fuel type: Petrol, Diesel, Electric, Hybrid, CNG")
    budget: int = Field(..., gt=0, description="Maximum budget in INR")
    engine_cc: int = Field(..., gt=0, description="Preferred engine capacity in CC")
    transmission: str = Field(..., description="Transmission type: Manual, Automatic, AMT, CVT, DCT")
    body_type: str = Field(..., description="Body type: Hatchback, Sedan, SUV, MUV, Crossover")
    
    # Optional fields
    seating_capacity: Optional[int] = Field(None, ge=2, le=10, description="Minimum seating capacity")
    min_mileage: Optional[float] = Field(None, gt=0, description="Minimum mileage in kmpl")
    brand: Optional[str] = Field(None, description="Preferred brand")
    required_features: Optional[List[str]] = Field(
        None, 
        description="Required features: Sunroof, Touchscreen, Rear_Camera, etc."
    )
    
    @validator('fuel_type')
    def validate_fuel_type(cls, v):
        valid_types = ['petrol', 'diesel', 'electric', 'hybrid', 'cng']
        if v.lower() not in valid_types:
            raise ValueError(f'Fuel type must be one of: {", ".join(valid_types)}')
        return v
    
    @validator('transmission')
    def validate_transmission(cls, v):
        valid_types = ['manual', 'automatic', 'amt', 'cvt', 'dct']
        if v.lower() not in valid_types:
            raise ValueError(f'Transmission must be one of: {", ".join(valid_types)}')
        return v
    
    @validator('body_type')
    def validate_body_type(cls, v):
        valid_types = ['hatchback', 'sedan', 'suv', 'muv', 'crossover', 'coupe']
        if v.lower() not in valid_types:
            raise ValueError(f'Body type must be one of: {", ".join(valid_types)}')
        return v
    
    class Config:
        schema_extra = {
            "example": {
                "year": 2022,
                "fuel_type": "Petrol",
                "budget": 1500000,
                "engine_cc": 1200,
                "transmission": "Automatic",
                "body_type": "SUV",
                "seating_capacity": 5,
                "min_mileage": 15.0,
                "brand": "Hyundai",
                "required_features": ["Touchscreen", "Rear_Camera"]
            }
        }


class CarRecommendation(BaseModel):
    brand: str
    model: str
    year: int
    price: int
    fuel_type: str
    transmission: str
    body_type: str
    engine_cc: int
    mileage: float
    seating_capacity: int

    airbags: Optional[int] = None
    features: Optional[dict] = None
    match_score: Optional[float] = None
    price_match: Optional[float] = None
    recommendation_reason: Optional[str] = None
    total_score: Optional[float] = None

    class Config:
        extra = "allow"



class RecommendationResponse(BaseModel):
    """API response model"""
    success: bool
    message: Optional[str] = None
    total_matches: Optional[int] = None
    recommendations: List[CarRecommendation] = []


class HealthResponse(BaseModel):
    """Health check response"""
    status: str
    model_loaded: bool
    total_cars: int


# API Endpoints
@app.get("/", tags=["General"])
async def root():
    """Root endpoint"""
    return {
        "message": "Car Recommendation API",
        "version": "1.0.0",
        "endpoints": {
            "health": "/health",
            "recommend": "/api/recommend",
            "filters": "/api/filters",
            "docs": "/docs"
        }
    }


@app.get("/health", response_model=HealthResponse, tags=["General"])
async def health_check():
    """Health check endpoint"""
    model_loaded = hasattr(recommender, 'data') and recommender.data is not None
    total_cars = len(recommender.data) if model_loaded else 0
    
    return {
        "status": "healthy" if model_loaded else "model not loaded",
        "model_loaded": model_loaded,
        "total_cars": total_cars
    }


@app.get("/api/filters", tags=["Filters"])
async def get_available_filters():
    """Get all available filter options from the dataset"""
    if not hasattr(recommender, 'data'):
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    data = recommender.data
    
    return {
        "fuel_types": sorted(data['Fuel_Type'].unique().tolist()),
        "transmissions": sorted(data['Transmission'].unique().tolist()),
        "body_types": sorted(data['Body_Type'].unique().tolist()),
        "brands": sorted(data['Brand'].unique().tolist()),
        "year_range": {
            "min": int(data['Year'].min()),
            "max": int(data['Year'].max())
        },
        "price_range": {
            "min": int(data['Price_INR'].min()),
            "max": int(data['Price_INR'].max())
        },
        "engine_cc_range": {
            "min": int(data['Engine_CC'].min()),
            "max": int(data['Engine_CC'].max())
        },
        "available_features": [
            "Sunroof", "Touchscreen", "Rear_Camera", "Parking_Sensors",
            "Alloy_Wheels", "Cruise_Control", "Leather_Seats", "Climate_Control"
        ]
    }


@app.post("/api/recommend", response_model=RecommendationResponse, tags=["Recommendations"])
async def get_recommendations(requirements: CarRequirements):
    """
    Get top 3 car recommendations based on user requirements
    
    **Mandatory Parameters:**
    - year: Minimum manufacturing year (2018-2025)
    - fuel_type: Petrol, Diesel, Electric, Hybrid, or CNG
    - budget: Maximum budget in INR
    - engine_cc: Preferred engine capacity in CC
    - transmission: Manual, Automatic, AMT, CVT, or DCT
    - body_type: Hatchback, Sedan, SUV, MUV, or Crossover
    
    **Optional Parameters:**
    - seating_capacity: Minimum seats required
    - min_mileage: Minimum fuel efficiency in kmpl
    - brand: Preferred brand name
    - required_features: List of must-have features
    """
    if not hasattr(recommender, 'data'):
        raise HTTPException(
            status_code=503, 
            detail="Recommendation model is not loaded. Please contact administrator."
        )
    
    try:
        # Convert request to dict
        requirements_dict = requirements.dict()
        
        # Get recommendations
        result = recommender.recommend(requirements_dict)
        
        if not result['success']:
            return RecommendationResponse(
                success=False,
                message=result['message'],
                recommendations=[]
            )
        
        return RecommendationResponse(
            success=True,
            message=f"Found {result['total_matches']} matching cars. Showing top 3.",
            total_matches=result['total_matches'],
            recommendations=result['recommendations']
        )
    
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Error generating recommendations: {str(e)}"
        )


@app.get("/api/brands", tags=["Filters"])
async def get_brands():
    """Get list of all available brands"""
    if not hasattr(recommender, 'data'):
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    brands = sorted(recommender.data['Brand'].unique().tolist())
    return {"brands": brands, "count": len(brands)}


@app.get("/api/brands/{brand}/models", tags=["Filters"])
async def get_models_by_brand(brand: str):
    """Get all models for a specific brand"""
    if not hasattr(recommender, 'data'):
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    data = recommender.data
    brand_data = data[data['Brand'].str.lower() == brand.lower()]
    
    if len(brand_data) == 0:
        raise HTTPException(status_code=404, detail=f"Brand '{brand}' not found")
    
    models = sorted(brand_data['Model'].unique().tolist())
    
    return {
        "brand": brand,
        "models": models,
        "count": len(models),
        "price_range": {
            "min": int(brand_data['Price_INR'].min()),
            "max": int(brand_data['Price_INR'].max())
        }
    }


@app.get("/api/stats", tags=["Statistics"])
async def get_statistics():
    """Get dataset statistics"""
    if not hasattr(recommender, 'data'):
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    data = recommender.data
    
    return {
        "total_cars": len(data),
        "brands": data['Brand'].nunique(),
        "models": data['Model'].nunique(),
        "fuel_types": data['Fuel_Type'].value_counts().to_dict(),
        "body_types": data['Body_Type'].value_counts().to_dict(),
        "transmissions": data['Transmission'].value_counts().to_dict(),
        "price_statistics": {
            "min": int(data['Price_INR'].min()),
            "max": int(data['Price_INR'].max()),
            "mean": int(data['Price_INR'].mean()),
            "median": int(data['Price_INR'].median())
        },
        "year_range": {
            "oldest": int(data['Year'].min()),
            "newest": int(data['Year'].max())
        }
    }


# Run the application
if __name__ == "__main__":
    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info"
    )
    
# To run: uvicorn main:app --reload --host 0.0.0.0 --port 8000