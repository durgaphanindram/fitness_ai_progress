from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, field_validator
from typing import Optional
from datetime import datetime
import motor.motor_asyncio
import os
from dotenv import load_dotenv
from openai import OpenAI
import uuid

# =============================
# Load env
# =============================
load_dotenv()

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
OPENAI_MODEL = os.getenv("OPENAI_MODEL")
MONGODB_URI = os.getenv("MONGODB_URI")
MONGODB_DB = os.getenv("MONGODB_DB")

client = OpenAI(api_key=OPENAI_API_KEY)

# =============================
# App
# =============================
app = FastAPI(title="AI Fitness Management System")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# =============================
# DB
# =============================
mongo = motor.motor_asyncio.AsyncIOMotorClient(MONGODB_URI)
db = mongo[MONGODB_DB]

users_col = db["users"]
plans_col = db["plans"]
progress_col = db["progress"]

# =============================
# Models
# =============================
class UserCreate(BaseModel):
    name: str
    age: int
    height: float
    weight: float
    gender: str

    @field_validator("gender")
    @classmethod
    def validate_gender(cls, v):
        return v.lower() if v.lower() in ["male", "female"] else "male"


class PlanRequest(BaseModel):
    user_id: str
    goal: str
    workout_intensity: str
    dietary_preference: str
    allergies: Optional[str] = ""

    @field_validator("goal")
    @classmethod
    def validate_goal(cls, v):
        return v.lower() if v.lower() in ["lose", "gain", "maintain"] else "maintain"


class WeeklyProgress(BaseModel):
    user_id: str
    weight: float
    workout_adherence: str  # complete / partial / skipped


# =============================
# Health logic
# =============================
MIN_CALORIES = 1200

def bmi(w, h): return round(w / ((h / 100) ** 2), 2)

def bmr(w, h, a, g):
    return round(10*w + 6.25*h - 5*a + (5 if g == "male" else -161), 2)

def tdee(b, i):
    return round(b * {"low":1.2,"medium":1.55,"high":1.725}.get(i,1.55), 2)

def target_cals(t, g):
    if g == "lose": return max(MIN_CALORIES, int(t*0.85))
    if g == "gain": return int(t*1.12)
    return int(t)

def water(w): return round(w * 0.035, 2)

# =============================
# AI Helper
# =============================
def ai_generate(prompt: str) -> str:
    res = client.chat.completions.create(
        model=OPENAI_MODEL,
        messages=[
            {"role": "system", "content": "You are a professional fitness trainer and nutritionist."},
            {"role": "user", "content": prompt}
        ],
        temperature=0.7
    )
    return res.choices[0].message.content

# =============================
# 1️⃣ Create User
# =============================
@app.post("/users/create")
async def create_user(user: UserCreate):
    user_id = str(uuid.uuid4())

    await users_col.insert_one({
        "user_id": user_id,
        **user.dict(),
        "created_at": datetime.utcnow()
    })

    return {"user_id": user_id}

# =============================
# 2️⃣ Generate Weekly Workout
# =============================
@app.post("/plans/workout")
async def generate_workout(req: PlanRequest):
    user = await users_col.find_one({"user_id": req.user_id})
    if not user:
        raise HTTPException(404, "User not found")

    last_progress = await progress_col.find_one(
        {"user_id": req.user_id},
        sort=[("created_at", -1)]
    )

    bmi_val = bmi(user["weight"], user["height"])
    bmr_val = bmr(user["weight"], user["height"], user["age"], user["gender"])
    tdee_val = tdee(bmr_val, req.workout_intensity)
    calories = target_cals(tdee_val, req.goal)

    feedback = (
        f"Last week adherence: {last_progress['workout_adherence']}."
        if last_progress else "No previous progress data."
    )

    prompt = f"""
Create a 7-day weekly workout plan.

User:
Age: {user['age']}
Gender: {user['gender']}
Goal: {req.goal}
Workout intensity: {req.workout_intensity}
{feedback}

Include:
- Daily workout split
- Sets & reps
- Rest days
- Safety tips
"""

    plan = ai_generate(prompt)

    await plans_col.insert_one({
        "user_id": req.user_id,
        "type": "workout",
        "plan": plan,
        "metrics": {
            "bmi": bmi_val,
            "daily_target_calories": calories,
            "water_liters": water(user["weight"])
        },
        "created_at": datetime.utcnow()
    })

    return {"workout_plan": plan}

# =============================
# 3️⃣ Generate Weekly Diet
# =============================
@app.post("/plans/diet")
async def generate_diet(req: PlanRequest):
    user = await users_col.find_one({"user_id": req.user_id})
    if not user:
        raise HTTPException(404, "User not found")

    bmr_val = bmr(user["weight"], user["height"], user["age"], user["gender"])
    tdee_val = tdee(bmr_val, req.workout_intensity)
    calories = target_cals(tdee_val, req.goal)

    prompt = f"""
Create a 7-day diet plan.

User:
Goal: {req.goal}
Diet preference: {req.dietary_preference}
Allergies: {req.allergies}
Target calories: {calories}

Include:
- Daily meals
- Calories per meal
- Hydration tips
"""

    plan = ai_generate(prompt)

    await plans_col.insert_one({
        "user_id": req.user_id,
        "type": "diet",
        "plan": plan,
        "created_at": datetime.utcnow()
    })

    return {"diet_plan": plan}

# =============================
# 4️⃣ Weekly Progress Tracking
# =============================
@app.post("/progress/weekly")
async def weekly_progress(progress: WeeklyProgress):
    await progress_col.insert_one({
        **progress.dict(),
        "created_at": datetime.utcnow()
    })

    return {"status": "Weekly progress recorded"}

# =============================
# Health Check
# =============================
@app.get("/")
def root():
    return {"status": "AI Fitness Management Backend Running"}
