from __future__ import annotations

from fastapi import FastAPI, File, Form, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from ml.matcher import analyze_resume_vs_job


app = FastAPI(title="AI Recruiter Assistant API", version="1.0.0")

# Allow frontend running from any origin (including file://)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class MatchResponse(BaseModel):
    matchScore: float = Field(..., ge=0, le=100, description="Match score from 0-100")
    missingSkills: list[str] = Field(default_factory=list)
    topJobKeywords: list[str] = Field(default_factory=list)


@app.get("/", tags=["health"])
def root():
    return {"message": "AI Recruiter Assistant API is running."}


@app.post("/match-score", response_model=MatchResponse, tags=["matching"])
async def match_score(
    resume: UploadFile = File(..., description="PDF resume file"),
    jobDescription: str = Form(..., description="Job description text"),
):
    """
    Accept a PDF resume + job description and return:
      - matchScore (0-100)
      - missingSkills (simple keyword/skill gaps)
      - topJobKeywords (what the model thinks matters in the JD)
    """
    result = await analyze_resume_vs_job(resume_file=resume, job_description=jobDescription)
    return MatchResponse(**result)

