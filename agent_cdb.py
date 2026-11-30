import os
import pdfplumber
from typing import Dict, List, Any
from pydantic import BaseModel, Field
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import SystemMessage

# ==========================================
# 1. SCHEMAS (Structured Outputs)
# ==========================================
class InterviewContext(BaseModel):
    role_title: str
    seniority_level: str = Field(default="Unknown")
    must_have_tech: list[str] = Field(default_factory=list)
    interview_focus_areas: list[str] = Field(description="3-5 specific technical topics to grill the candidate on.")
    candidate_background: str = Field(default="No resume provided. Assess entirely based on JD.")

class TurnEvaluation(BaseModel):
    concept_tested: str = Field(description="A 1-3 word tag for the specific concept tested (e.g., 'React Hooks', 'SQL Joins').")
    linked_concept: str = Field(description="If this concept builds upon a PREVIOUS concept in this interview, write the previous concept's name here. Otherwise, write 'None'.")
    depth: str = Field(description="Classify the candidate's answer as: 'surface', 'partial', or 'deep'.")
    
    # --- Multi-Dimensional Scoring ---
    correctness_score: int = Field(description="Score 1 to 5 for pure technical accuracy.")
    confidence_score: int = Field(description="Score 1 to 5 for how assertively they answered.")
    problem_solving_score: int = Field(description="Score 1 to 5 for analytical thinking and edge-case awareness.")
    communication_score: int = Field(description="Score 1 to 5 for clarity, conciseness, and articulation.")
    
    tone_shift_flag: bool = Field(description="True if there's a suspicious tone/vocabulary shift.")
    internal_reasoning: str = Field(description="1-sentence internal justification for the scores.")
    ai_spoken_response: str = Field(description="What you will actually say to the candidate.")

class InterviewEvaluation(BaseModel):
    strengths: list[str] = Field(description="Core technical areas where candidate excelled.")
    gaps: list[str] = Field(description="Topics where candidate lacked depth or struggled.")
    technical_rating: float = Field(description="Overall technical coverage/breadth rating from 1.0 to 5.0.")
    recommendation: str = Field(description="Hire/No-Hire and a 1-sentence justification.")

# ==========================================
# 2. HELPER FUNCTIONS
# ==========================================
def extract_text_from_pdf(uploaded_file) -> str:
    text = ""
    try:
        with pdfplumber.open(uploaded_file) as pdf:
            for page in pdf.pages:
                extracted = page.extract_text()
                if extracted:
                    text += extracted + "\n"
    except Exception as e:
        print(f"Error reading PDF: {e}")
    return text

def get_llm(temperature=0.7):
    api_key = os.getenv("GEMINI_API_KEY") 
    if not api_key:
        raise ValueError("GEMINI_API_KEY not found in your .env file.")
    return ChatGoogleGenerativeAI(model="gemini-2.5-flash", google_api_key=api_key, temperature=temperature)

# ==========================================
# 3. CORE AGENT FUNCTIONS
# ==========================================
def analyze_documents(jd_file, resume_file=None) -> InterviewContext:
    jd_text = extract_text_from_pdf(jd_file)
    resume_text = extract_text_from_pdf(resume_file) if resume_file else "None provided."
    prompt = f"Extract requirements. JD: {jd_text} \n RESUME: {resume_text}"
    
    llm = get_llm(temperature=0.0)
    structured_llm = llm.with_structured_output(InterviewContext)
    return structured_llm.invoke(prompt)

def get_agent_system_prompt(context: InterviewContext) -> SystemMessage:
    prompt = f"""
    You are an Elite Technical Interviewer.
    ROLE: {context.role_title} | LEVEL: {context.seniority_level}
    CORE TECH: {', '.join(context.must_have_tech)}
    TOPICS TO COVER: {', '.join(context.interview_focus_areas)}

    DIRECTIVES:
    1. DEPTH: If the user's answer is 'surface', your next question MUST probe deeper into that same topic.
    2. SCORING: Evaluate Correctness (facts), Problem Solving (edge cases), Communication (clarity), and Confidence.
    3. CHEATING: Flag sudden shifts to textbook-perfect definitions (tone_shift_flag = True).
    4. SCRIPT: Provide brief, conversational feedback before asking the next question.
    """
    return SystemMessage(content=prompt)

def evaluate_turn(history: list) -> TurnEvaluation:
    llm = get_llm(temperature=0.2)
    structured_llm = llm.with_structured_output(TurnEvaluation)
    return structured_llm.invoke(history)

def generate_final_report(history: list) -> InterviewEvaluation:
    llm = get_llm(temperature=0.0)
    structured_llm = llm.with_structured_output(InterviewEvaluation)
    return structured_llm.invoke(history)

# ==========================================
# 4. DETERMINISTIC DECISION TREE
# ==========================================
THRESHOLDS = {
    "technical_fail": 3.0,
    "exceptional_mastery": 4.2,
    "exceptional_reasoning": 4.0,
    "clear_communication": 3.5,
    "low_reasoning": 3.0,
    "high_confidence": 4.0,
    "poor_clarity": 2.5,
    "poor_coverage": 3.0,
    "confidence_gap_alert": 2.0
}

def run_decision_tree(features: Dict[str, float]) -> Dict[str, Any]:
    """Evaluates candidate using a priority-ordered decision tree (No-Rejection version)."""
    
    def clamp(v: float) -> float:
        return max(1.0, min(5.0, float(v)))
        
    u  = clamp(features.get("understanding", 1.0))
    r  = clamp(features.get("reasoning", 1.0))
    cl = clamp(features.get("clarity", 1.0))
    co = clamp(features.get("confidence", 1.0))
    cv = clamp(features.get("coverage", 1.0))

    # DERIVED METRICS
    technical_mastery = (u + r) / 2.0
    confidence_gap    = co - u 
    overall_score     = (u + r + cl + cv) / 4.0

    decision = "Pending"
    reason = ""
    risk_flags: List[str] = []
    decision_confidence = "Medium"

    # 🚫 CRITICAL FAIL -> Converted to RED FLAG Review
    if u < THRESHOLDS["technical_fail"]:
        decision = "High Risk - Needs Review"
        reason = f"Core technical understanding ({u:.1f}/5.0) falls below the baseline. Flagged for manual review rather than auto-rejection."
        risk_flags.append("RED FLAG: INSUFFICIENT_TECHNICAL_FOUNDATION")
        decision_confidence = "High"

    # 🌟 EXCEPTIONAL
    elif technical_mastery >= THRESHOLDS["exceptional_mastery"] and r >= THRESHOLDS["exceptional_reasoning"]:
        if cl >= THRESHOLDS["clear_communication"]:
            decision = "Strong Hire"
            reason = "Exceptional technical depth, analytical reasoning, and clear communication."
            decision_confidence = "High"
        else:
            decision = "Hire"
            reason = "Outstanding technical & reasoning skills. Communication is adequate but would benefit from coaching."
            decision_confidence = "Medium-High"

    # ⚠️ RISK: Dunning-Kruger -> Converted to RED FLAG
    elif r < THRESHOLDS["low_reasoning"] and co >= THRESHOLDS["high_confidence"]:
        decision = "High Risk - Needs Review"
        reason = f"High confidence ({co:.1f}) paired with weak reasoning ({r:.1f}) indicates poor self-assessment."
        risk_flags.append("RED FLAG: OVERCONFIDENT_LOW_REASONING")
        decision_confidence = "High"

    # ⚖️ CALIBRATION MISMATCH
    elif abs(confidence_gap) >= THRESHOLDS["confidence_gap_alert"]:
        decision = "Leaning No-Hire (Review Required)"
        if confidence_gap > 0:
            reason = f"Overconfidence detected (Gap: +{confidence_gap:.1f}). Candidate asserts strong knowledge but lacks technical depth."
        else:
            reason = f"Underconfidence detected (Gap: {confidence_gap:.1f}). Candidate has solid knowledge but lacks assertiveness."
        risk_flags.append("POOR_SELF_CALIBRATION")
        decision_confidence = "Medium"

    # 🗣️ COMMUNICATION BARRIER
    elif cl < THRESHOLDS["poor_clarity"]:
        decision = "Discuss / Coach"
        reason = f"Technical foundation is present, but communication clarity ({cl:.1f}/5.0) may hinder team collaboration."
        risk_flags.append("COMMUNICATION_BARRIER")
        decision_confidence = "Medium"

    # 📉 COVERAGE/CONSISTENCY
    elif cv < THRESHOLDS["poor_coverage"]:
        decision = "Discuss / Probe Further"
        reason = f"Inconsistent technical coverage ({cv:.1f}/5.0). Suggests narrow expertise rather than broad competency."
        risk_flags.append("INCONSISTENT_COVERAGE")
        decision_confidence = "Medium-Low"

    # ✅ DEFAULT: Meets baseline
    else:
        decision = "Hire"
        reason = "Meets all baseline requirements with balanced technical and communication skills."
        decision_confidence = "Medium"

    # ACTIONABLE NEXT STEPS
    next_steps = []
    if decision == "Strong Hire":
        next_steps.append("Fast-track to final round or offer discussion.")
    elif "High Risk" in decision or "Leaning" in decision:
        next_steps.append("Do NOT auto-reject. Human review required for flagged risk areas.")
    elif "Discuss" in decision or "Coach" in decision:
        next_steps.append("Schedule targeted technical deep-dive or communication assessment.")
    else:
        next_steps.append("Proceed to next stage.")

    return {
        "decision": decision,
        "reason": reason,
        "decision_confidence": decision_confidence,
        "risk_flags": risk_flags,
        "next_steps": next_steps,
        "metrics": {"understanding": round(u, 2), "reasoning": round(r, 2), "clarity": round(cl, 2), "coverage": round(cv, 2), "confidence": round(co, 2)}
    }