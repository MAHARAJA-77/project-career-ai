import os
import time
from pathlib import Path
from typing import List, Optional, Sequence, Type, TypeVar

import pymupdf
from docx import Document
from dotenv import load_dotenv
from google import genai
from google.genai import errors, types
from pydantic import BaseModel, Field

ENV_PATH = Path(__file__).resolve().parent / ".env"
load_dotenv(dotenv_path=ENV_PATH, override=True)

MODEL_NAME = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
DEFAULT_FALLBACK = os.getenv("GEMINI_FALLBACK_MODEL", "gemini-4-hydrogen")
FALLBACK_MODELS_ENV = os.getenv("GEMINI_FALLBACK_MODELS", "gemini-4-hydrogen,gemini-3.8-flash")

SchemaT = TypeVar("SchemaT", bound=BaseModel)


def _parse_fallback_models(primary: str, single_fallback: str, multi_env: str) -> List[str]:
    candidates: List[str] = []
    if multi_env.strip():
        candidates.extend([m.strip() for m in multi_env.split(",") if m.strip()])
    elif single_fallback.strip():
        candidates.append(single_fallback.strip())

    ordered: List[str] = []
    seen = {primary.strip()}
    for m in candidates:
        if m not in seen:
            seen.add(m)
            ordered.append(m)
    return ordered


# ---------------------------------------------------------
# 1. Structured Schemas (Share with Member 2 & Member 4)
# ---------------------------------------------------------
class ExperienceItem(BaseModel):
    role: str = ""
    company: str = ""
    duration: str = ""
    highlights: List[str] = Field(default_factory=list)


class ProjectItem(BaseModel):
    name: str = ""
    description: str = ""
    technologies: List[str] = Field(default_factory=list)


class StructuredResume(BaseModel):
    full_name: Optional[str] = None
    email: Optional[str] = None
    phone: Optional[str] = None
    location: Optional[str] = None
    summary: Optional[str] = None
    education: List[str] = Field(default_factory=list)
    experience: List[ExperienceItem] = Field(default_factory=list)
    projects: List[ProjectItem] = Field(default_factory=list)
    certifications: List[str] = Field(default_factory=list)
    skills: List[str] = Field(default_factory=list)


class SkillGroupItem(BaseModel):
    category: str = Field(description="e.g., Programming Languages, Backend, Tools")
    skills: List[str] = Field(default_factory=list)


class ResumeAnalysisResult(BaseModel):
    strengths: List[str] = Field(default_factory=list)
    missing_information: List[str] = Field(default_factory=list)
    skill_groups: List[SkillGroupItem] = Field(default_factory=list)
    suggested_role_categories: List[str] = Field(default_factory=list)
    normalized_skills: List[str] = Field(default_factory=list)


class ResumeImprovementItem(BaseModel):
    section: str = Field(description="e.g., Experience, Summary, Project")
    original_text: str
    suggested_text: str
    reason: str
    keywords_added: List[str] = Field(default_factory=list)


class FixMyResumeResult(BaseModel):
    improvements: List[ResumeImprovementItem] = Field(default_factory=list)
    general_tips: List[str] = Field(default_factory=list)


# ---------------------------------------------------------
# 2. PDF & DOCX Text Extraction
# ---------------------------------------------------------
def extract_text_from_pdf(file_path: str | Path) -> str:
    doc = pymupdf.open(str(file_path))
    try:
        pages_text: List[str] = []
        for page in doc:
            text = page.get_text("text").strip()
            if text:
                pages_text.append(text)
        return "\n\n".join(pages_text).strip()
    finally:
        doc.close()


def extract_text_from_docx(file_path: str | Path) -> str:
    doc = Document(str(file_path))
    parts: List[str] = []

    for para in doc.paragraphs:
        if para.text.strip():
            parts.append(para.text.strip())

    for table in doc.tables:
        for row in table.rows:
            row_cells = [cell.text.strip() for cell in row.cells if cell.text.strip()]
            if row_cells:
                parts.append(" | ".join(row_cells))

    return "\n".join(parts).strip()


def extract_resume_text(file_path: str | Path) -> str:
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"Resume file not found: {path}")

    ext = path.suffix.lower()
    if ext == ".pdf":
        text = extract_text_from_pdf(path)
    elif ext == ".docx":
        text = extract_text_from_docx(path)
    else:
        raise ValueError(f"Unsupported file format '{ext}'. Only PDF and DOCX are supported.")

    if not text or len(text.strip()) < 20:
        raise ValueError("Resume appears empty or has too little readable text.")

    return text


# ---------------------------------------------------------
# 3. Gemini Service Class
# ---------------------------------------------------------
class ResumeAIEngine:
    def __init__(
        self,
        api_key: Optional[str] = None,
        model: str = MODEL_NAME,
        fallback_model: Optional[str] = None,
        fallback_models: Optional[Sequence[str]] = None,
    ):
        key = (api_key or os.getenv("GEMINI_API_KEY") or "").strip().strip('"').strip("'")
        if not key:
            raise ValueError("GEMINI_API_KEY is not set in environment variables.")
        self.client = genai.Client(api_key=key)
        self.model = model.strip()

        if fallback_models is not None:
            self.fallback_models = [
                m.strip() for m in fallback_models if m.strip() and m.strip() != self.model
            ]
        elif fallback_model is not None:
            self.fallback_models = (
                [fallback_model.strip()]
                if fallback_model.strip() and fallback_model.strip() != self.model
                else []
            )
        else:
            self.fallback_models = _parse_fallback_models(
                self.model, DEFAULT_FALLBACK, FALLBACK_MODELS_ENV
            )

    def _generate_structured(
        self,
        prompt: str,
        schema: Type[SchemaT],
        temperature: float,
        error_context: str,
    ) -> SchemaT:
        models_to_try = [self.model, *self.fallback_models]
        last_error: Optional[Exception] = None

        for model_name in models_to_try:
            for attempt in range(2):
                try:
                    response = self.client.models.generate_content(
                        model=model_name,
                        contents=prompt,
                        config=types.GenerateContentConfig(
                            response_mime_type="application/json",
                            response_schema=schema,
                            temperature=temperature,
                        ),
                    )
                    if not response.text:
                        raise RuntimeError(f"Empty response from Gemini while {error_context}.")
                    return schema.model_validate_json(response.text)
                except errors.ServerError as exc:
                    last_error = exc
                    if attempt == 0:
                        time.sleep(2)
                except errors.ClientError as exc:
                    if exc.code == 429:
                        last_error = exc
                        if attempt == 0:
                            time.sleep(3)
                    else:
                        raise RuntimeError(
                            f"Client error ({exc.code}) while {error_context} using '{model_name}': {exc.message}"
                        ) from exc

        raise RuntimeError(
            f"Model overloaded/unavailable while {error_context} after trying {models_to_try}: {last_error}"
        ) from last_error

    def structure_resume(self, resume_text: str) -> StructuredResume:
        if not resume_text or not resume_text.strip():
            raise ValueError("Resume text cannot be empty.")

        prompt = f"""
Extract structured candidate information strictly from the resume text below.
Rules:
- Do NOT invent or assume facts, dates, companies, degrees, projects, or skills not present in the text.
- If a field is missing or unclear, leave it null or an empty list.
- Deduplicate repeated skills while preserving exact terms from the resume.

RESUME TEXT:
\"\"\"
{resume_text}
\"\"\"
"""
        return self._generate_structured(
            prompt=prompt,
            schema=StructuredResume,
            temperature=0.1,
            error_context="structuring resume",
        )

    def analyze_resume(self, structured_resume: StructuredResume) -> ResumeAnalysisResult:
        profile_json = structured_resume.model_dump_json(indent=2)
        prompt = f"""
Analyze this structured candidate profile factually and concisely.
Rules:
- Base everything strictly on the provided structured profile.
- Identify key strengths, missing or incomplete profile details, logical skill groups,
  suggested target role categories, and a clean deduplicated `normalized_skills` list
  for job matching.
- Do not fabricate experience or qualifications.

STRUCTURED PROFILE:
{profile_json}
"""
        result = self._generate_structured(
            prompt=prompt,
            schema=ResumeAnalysisResult,
            temperature=0.2,
            error_context="analyzing resume",
        )

        seen = set()
        clean_skills: List[str] = []
        for skill in result.normalized_skills or structured_resume.skills:
            s = skill.strip()
            key = s.lower()
            if s and key not in seen:
                seen.add(key)
                clean_skills.append(s)
        result.normalized_skills = clean_skills
        return result

    def fix_my_resume(
        self,
        structured_resume: StructuredResume,
        target_role: Optional[str] = None,
        strict_fail: bool = False,
    ) -> FixMyResumeResult:
        profile_json = structured_resume.model_dump_json(indent=2)
        role_hint = (
            f"Target role focus: {target_role}"
            if target_role
            else "Target role focus: General alignment with candidate's existing background."
        )

        prompt = f"""
Improve the wording and clarity of existing resume points without inventing any facts.
Strict truthfulness rules:
- NEVER invent new skills, metrics/percentages, employers, degrees, certifications, or achievements.
- Only rewrite or sharpen phrasing based on facts already present in the candidate profile.
- Return each suggestion with `original_text`, `suggested_text`, `reason`, and `keywords_added` (only keywords grounded in the candidate's actual background).
- {role_hint}

CANDIDATE PROFILE:
{profile_json}
"""
        try:
            return self._generate_structured(
                prompt=prompt,
                schema=FixMyResumeResult,
                temperature=0.3,
                error_context="generating resume improvements",
            )
        except RuntimeError:
            if strict_fail:
                raise
            return FixMyResumeResult(
                improvements=[],
                general_tips=[
                    "Resume phrasing suggestions are temporarily unavailable due to high model demand; please retry shortly."
                ],
            )

    def run_pipeline(
        self,
        file_path: str | Path,
        target_role: Optional[str] = None,
    ) -> dict:
        raw_text = extract_resume_text(file_path)
        structured = self.structure_resume(raw_text)
        analysis = self.analyze_resume(structured)
        improvements = self.fix_my_resume(structured, target_role=target_role)
        return {
            "char_count": len(raw_text),
            "structured_resume": structured,
            "analysis": analysis,
            "improvements": improvements,
        }


# ---------------------------------------------------------
# 4. Local Test Runner
# ---------------------------------------------------------
if __name__ == "__main__":
    sample_file = "sample_resume.pdf"  # Ungal resume file per inga maathikkonga
    if Path(sample_file).exists():
        engine = ResumeAIEngine()
        result = engine.run_pipeline(sample_file, target_role="Backend / AI Engineer")
        print(f"Extracted {result['char_count']} characters.")

        print("\n--- Structured Resume ---")
        print(result["structured_resume"].model_dump_json(indent=2))

        print("\n--- Resume Analysis ---")
        print(result["analysis"].model_dump_json(indent=2))

        print("\n--- Fix My Resume ---")
        print(result["improvements"].model_dump_json(indent=2))
    else:
        print(f"'{sample_file}' not found in {Path.cwd()}. Put a PDF/DOCX file here and update `sample_file`.")