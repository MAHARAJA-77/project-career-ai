import json
import os
import re
import sys
import time
import webbrowser
from pathlib import Path
from typing import List, Literal, Optional, Sequence, Type, TypeVar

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
OUTPUT_DIR_ENV = os.getenv("RESUME_OUTPUT_DIR", "").strip()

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


def _normalize_url(raw_url: str) -> Optional[str]:
    cleaned = raw_url.strip().rstrip(".,);]>\"'")
    if not cleaned:
        return None
    if cleaned.lower().startswith(("mailto:", "tel:")):
        return cleaned
    if not re.match(r"^[a-zA-Z][a-zA-Z0-9+.-]*://", cleaned):
        if re.match(
            r"^(www\.|github\.com/|linkedin\.com/|gitlab\.com/|huggingface\.co/|drive\.google\.com/|docs\.google\.com/)",
            cleaned,
            re.IGNORECASE,
        ):
            cleaned = f"https://{cleaned}"
        elif "." in cleaned and " " not in cleaned:
            cleaned = f"https://{cleaned}"
        else:
            return None
    return cleaned


def _dedupe_preserve_order(items: List[str]) -> List[str]:
    seen = set()
    result: List[str] = []
    for item in items:
        val = item.strip()
        if not val:
            continue
        key = val.lower()
        if key not in seen:
            seen.add(key)
            result.append(val)
    return result


# ---------------------------------------------------------
# 1. Structured Schemas (Share with Member 2 & Member 4)
# ---------------------------------------------------------
class ResumeLinkItem(BaseModel):
    label: str = Field(default="Link", description="e.g., GitHub, LinkedIn, Portfolio, Project Demo, Website")
    url: str


class ExperienceItem(BaseModel):
    role: str = ""
    company: str = ""
    duration: str = ""
    responsibilities: List[str] = Field(default_factory=list)
    achievements: List[str] = Field(default_factory=list)
    highlights: List[str] = Field(default_factory=list)


class ProjectItem(BaseModel):
    name: str = ""
    description: str = ""
    technologies: List[str] = Field(default_factory=list)
    links: List[str] = Field(default_factory=list)


class StructuredResume(BaseModel):
    full_name: Optional[str] = None
    email: Optional[str] = None
    phone: Optional[str] = None
    location: Optional[str] = None
    summary: Optional[str] = None
    github_url: Optional[str] = None
    linkedin_url: Optional[str] = None
    portfolio_url: Optional[str] = None
    links: List[ResumeLinkItem] = Field(default_factory=list)
    education: List[str] = Field(default_factory=list)
    experience: List[ExperienceItem] = Field(default_factory=list)
    responsibilities: List[str] = Field(default_factory=list)
    achievements: List[str] = Field(default_factory=list)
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
    section: str = Field(description="e.g., Experience, Achievements, Responsibilities, Summary, Project")
    priority: Literal["High", "Medium", "Low"] = "Medium"
    original_text: str
    suggested_text: str
    reason: str
    keywords_added: List[str] = Field(default_factory=list)


class FixMyResumeResult(BaseModel):
    improvements: List[ResumeImprovementItem] = Field(default_factory=list)
    action_checklist: List[str] = Field(
        default_factory=list,
        description="Concrete next edits the candidate should make based on missing info and weak phrasing.",
    )
    general_tips: List[str] = Field(default_factory=list)


# ---------------------------------------------------------
# 2. PDF & DOCX Text + Hyperlink Extraction
# ---------------------------------------------------------
URL_PATTERN = re.compile(
    r"(?:https?://|www\.|(?:github\.com|linkedin\.com|gitlab\.com|huggingface\.co|drive\.google\.com|docs\.google\.com)/)[^\s<>\"']+",
    re.IGNORECASE,
)


def extract_text_and_links_from_pdf(file_path: str | Path) -> tuple[str, List[str]]:
    doc = pymupdf.open(str(file_path))
    try:
        pages_text: List[str] = []
        found_links: List[str] = []

        for page in doc:
            text = page.get_text("text").strip()
            if text:
                pages_text.append(text)
                found_links.extend(URL_PATTERN.findall(text))

            for link in page.get_links():
                uri = link.get("uri")
                if isinstance(uri, str) and uri.strip():
                    found_links.append(uri.strip())

        normalized_links: List[str] = []
        for raw in found_links:
            norm = _normalize_url(raw)
            if norm:
                normalized_links.append(norm)

        return "\n\n".join(pages_text).strip(), _dedupe_preserve_order(normalized_links)
    finally:
        doc.close()


def _iter_docx_paragraphs(container):
    for para in container.paragraphs:
        if para.text.strip():
            yield para.text.strip()
    for table in container.tables:
        for row in table.rows:
            row_cells = [cell.text.strip() for cell in row.cells if cell.text.strip()]
            if row_cells:
                yield " | ".join(row_cells)
            for cell in row.cells:
                yield from _iter_docx_paragraphs(cell)


def _extract_docx_hyperlinks(doc: Document) -> List[str]:
    urls: List[str] = []
    rel_map = {
        rel.rId: rel.target_ref
        for rel in doc.part.rels.values()
        if getattr(rel, "is_external", False) and getattr(rel, "target_ref", None)
    }

    for elem in doc.element.body.iter():
        if elem.tag.endswith("}hyperlink"):
            r_id = elem.attrib.get("{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id")
            if r_id and r_id in rel_map:
                urls.append(rel_map[r_id])
            link_text = "".join(t.text or "" for t in elem.iter() if t.tag.endswith("}t")).strip()
            if link_text:
                urls.append(link_text)

    normalized: List[str] = []
    for raw in urls:
        norm = _normalize_url(raw)
        if norm:
            normalized.append(norm)
    return _dedupe_preserve_order(normalized)


def extract_text_and_links_from_docx(file_path: str | Path) -> tuple[str, List[str]]:
    doc = Document(str(file_path))
    parts = list(_iter_docx_paragraphs(doc))
    full_text = "\n".join(parts).strip()

    found_links = _extract_docx_hyperlinks(doc)
    found_links.extend(URL_PATTERN.findall(full_text))

    normalized_links: List[str] = []
    for raw in found_links:
        norm = _normalize_url(raw)
        if norm:
            normalized_links.append(norm)

    return full_text, _dedupe_preserve_order(normalized_links)


def extract_resume_content(file_path: str | Path) -> tuple[str, List[str]]:
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"Resume file not found: {path}")

    ext = path.suffix.lower()
    if ext == ".pdf":
        text, links = extract_text_and_links_from_pdf(path)
    elif ext == ".docx":
        text, links = extract_text_and_links_from_docx(path)
    else:
        raise ValueError(f"Unsupported file format '{ext}'. Only PDF and DOCX are supported.")

    if not text or len(text.strip()) < 20:
        raise ValueError("Resume appears empty or has too little readable text.")

    return text, links


def open_resume_links(links: Sequence[str]) -> List[str]:
    opened: List[str] = []
    for url in _dedupe_preserve_order(list(links)):
        if url.startswith(("http://", "https://")):
            webbrowser.open(url)
            opened.append(url)
    return opened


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
                    last_error = exc
                    if exc.code == 429:
                        if attempt == 0:
                            time.sleep(3)
                    elif exc.code == 404:
                        break
                    else:
                        raise RuntimeError(
                            f"Client error ({exc.code}) while {error_context} using '{model_name}': {exc.message}"
                        ) from exc

        raise RuntimeError(
            f"Model overloaded/unavailable while {error_context} after trying {models_to_try}: {last_error}"
        ) from last_error

    def structure_resume(self, resume_text: str, extracted_links: Optional[List[str]] = None) -> StructuredResume:
        if not resume_text or not resume_text.strip():
            raise ValueError("Resume text cannot be empty.")

        detected_links = _dedupe_preserve_order(extracted_links or [])
        links_block = "\n".join(f"- {u}" for u in detected_links) if detected_links else "None detected automatically"

        prompt = f"""
Extract structured candidate information strictly from the resume text and extracted links below.
Rules:
- Do NOT invent or assume facts, dates, companies, degrees, projects, achievements, responsibilities, or skills not present in the text/links.
- Capture ALL links present in the resume (GitHub, LinkedIn, Portfolio, GitLab, Hugging Face, project demos, personal websites, etc.) into `links`, and populate `github_url`, `linkedin_url`, and `portfolio_url` when matching links exist.
- Separate `responsibilities` (duties, day-to-day work, ownership) and `achievements` (awards, honors, competitions, hackathons, milestones, standout accomplishments explicitly stated in the resume) both inside each `experience` item and at the top-level `responsibilities` / `achievements` lists.
- If a field is missing or unclear, leave it null or an empty list.
- Deduplicate repeated items while preserving exact terms/URLs from the resume.

DETECTED HYPERLINKS / URLS IN FILE:
{links_block}

RESUME TEXT:
\"\"\"
{resume_text}
\"\"\"
"""
        structured = self._generate_structured(
            prompt=prompt,
            schema=StructuredResume,
            temperature=0.1,
            error_context="structuring resume",
        )

        existing_urls = {
            norm
            for item in structured.links
            if (norm := _normalize_url(item.url))
        }
        for raw_url in detected_links:
            norm = _normalize_url(raw_url)
            if norm and norm not in existing_urls:
                label = "Link"
                lower_u = norm.lower()
                if "github.com" in lower_u:
                    label = "GitHub"
                elif "linkedin.com" in lower_u:
                    label = "LinkedIn"
                elif any(k in lower_u for k in ("portfolio", "vercel.app", "netlify.app", "github.io")):
                    label = "Portfolio"
                structured.links.append(ResumeLinkItem(label=label, url=norm))
                existing_urls.add(norm)

        for item in structured.links:
            norm = _normalize_url(item.url) or item.url.strip()
            lower_u = norm.lower()
            if not structured.github_url and "github.com" in lower_u:
                structured.github_url = norm
            elif not structured.linkedin_url and "linkedin.com" in lower_u:
                structured.linkedin_url = norm
            elif not structured.portfolio_url and (
                item.label.lower() == "portfolio"
                or any(k in lower_u for k in ("portfolio", "vercel.app", "netlify.app", "github.io"))
            ):
                structured.portfolio_url = norm

        rolled_resp: List[str] = list(structured.responsibilities)
        rolled_ach: List[str] = list(structured.achievements)
        for exp in structured.experience:
            exp.responsibilities = _dedupe_preserve_order(exp.responsibilities)
            exp.achievements = _dedupe_preserve_order(exp.achievements)
            exp.highlights = _dedupe_preserve_order(
                exp.highlights + exp.responsibilities + exp.achievements
            )
            rolled_resp.extend(exp.responsibilities)
            rolled_ach.extend(exp.achievements)

        structured.responsibilities = _dedupe_preserve_order(rolled_resp)
        structured.achievements = _dedupe_preserve_order(rolled_ach)
        return structured

    def analyze_resume(self, structured_resume: StructuredResume) -> ResumeAnalysisResult:
        profile_json = structured_resume.model_dump_json(indent=2)
        prompt = f"""
Analyze this structured candidate profile factually and concisely.
Rules:
- Base everything strictly on the provided structured profile.
- Identify key strengths, missing or incomplete profile details (check summary, links/GitHub/LinkedIn, measurable outcomes, achievements, responsibilities, contact gaps), logical skill groups,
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
        missing_information: Optional[List[str]] = None,
        target_role: Optional[str] = None,
        strict_fail: bool = False,
    ) -> FixMyResumeResult:
        profile_json = structured_resume.model_dump_json(indent=2)
        missing_json = json.dumps(missing_information or [], indent=2)
        role_hint = (
            f"Target role focus: {target_role}"
            if target_role
            else "Target role focus: General alignment with candidate's existing background."
        )

        prompt = f"""
Improve the wording and clarity of existing resume points (including responsibilities, achievements, experience, summary, and projects) without inventing any facts.
Strict truthfulness rules:
- NEVER invent new skills, metrics/percentages, employers, degrees, certifications, links, or achievements.
- Only rewrite or sharpen phrasing based on facts already present in the candidate profile.
- Assign a `priority` ("High", "Medium", or "Low") to each improvement based on recruiter impact.
- Return each suggestion with `section`, `priority`, `original_text`, `suggested_text`, `reason`, and `keywords_added` (only keywords grounded in the candidate's actual background).
- Provide a concise `action_checklist` addressing weak phrasing and the missing details listed below without fabricating data.
- {role_hint}

MISSING PROFILE DETAILS DETECTED:
{missing_json}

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
                action_checklist=[],
                general_tips=[
                    "Resume phrasing suggestions are temporarily unavailable due to high model demand; please retry shortly."
                ],
            )

    def run_pipeline(
        self,
        file_path: str | Path,
        target_role: Optional[str] = None,
        strict_fail: bool = False,
    ) -> dict:
        raw_text, extracted_links = extract_resume_content(file_path)
        structured = self.structure_resume(raw_text, extracted_links=extracted_links)
        analysis = self.analyze_resume(structured)
        improvements = self.fix_my_resume(
            structured,
            missing_information=analysis.missing_information,
            target_role=target_role,
            strict_fail=strict_fail,
        )

        resume_section = {
            "char_count": len(raw_text),
            "extracted_links": [item.url for item in structured.links],
            "structured_resume": structured,
            "skill_groups": analysis.skill_groups,
            "normalized_skills": analysis.normalized_skills,
        }

        main_section = {
            "target_role": target_role,
            "candidate_name": structured.full_name,
            "missed_in_resume": analysis.missing_information,
            "fix_my_resume": improvements,
            "important_features": {
                "key_strengths": analysis.strengths,
                "suggested_roles": analysis.suggested_role_categories,
                "top_skills": analysis.normalized_skills[:10],
                "total_links": len(structured.links),
                "total_responsibilities": len(structured.responsibilities),
                "total_achievements": len(structured.achievements),
                "total_projects": len(structured.projects),
                "total_experience_roles": len(structured.experience),
            },
        }

        return {
            "main_section": main_section,
            "resume_section": resume_section,
        }


def save_resume_output(
    result: dict,
    resume_path: str | Path,
    output_dir: Optional[str | Path] = None,
) -> Path:
    target_dir = (
        Path(output_dir).expanduser().resolve()
        if output_dir
        else (
            Path(OUTPUT_DIR_ENV).expanduser().resolve()
            if OUTPUT_DIR_ENV
            else Path(__file__).resolve().parent / "resume_outputs"
        )
    )
    target_dir.mkdir(parents=True, exist_ok=True)

    source_stem = Path(resume_path).stem
    output_path = target_dir / f"{source_stem}_output.json"

    serializable_payload = {
        "main_section": {
            **result["main_section"],
            "fix_my_resume": result["main_section"]["fix_my_resume"].model_dump(),
        },
        "resume_section": {
            **result["resume_section"],
            "structured_resume": result["resume_section"]["structured_resume"].model_dump(),
            "skill_groups": [sg.model_dump() for sg in result["resume_section"]["skill_groups"]],
        },
    }

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(serializable_payload, f, indent=2, ensure_ascii=False)

    return output_path


# ---------------------------------------------------------
# 4. Local Test Runner
# ---------------------------------------------------------
if __name__ == "__main__":
    cli_path = sys.argv[1] if len(sys.argv) > 1 else os.getenv("RESUME_PATH")
    cli_role = sys.argv[2] if len(sys.argv) > 2 else os.getenv("TARGET_ROLE", "Backend / AI Engineer")
    open_links_flag = "--open-links" in sys.argv[1:]
    resume_path = Path(cli_path or "Demo ATS Resume.docx").expanduser().resolve()

    if resume_path.exists():
        engine = ResumeAIEngine()
        result = engine.run_pipeline(resume_path, target_role=cli_role)
        saved_file = save_resume_output(result, resume_path)

        main_sec = result["main_section"]
        resume_sec = result["resume_section"]

        print(f"Saved JSON output to: {saved_file}")
        print("=========================================================")
        print("SECTION 1: MAIN (MISSED, FIX MY RESUME & KEY FEATURES)")
        print("=========================================================")
        print("\n[1] Missed Information in Resume:")
        for item in main_sec["missed_in_resume"] or ["None detected"]:
            print(f"  - {item}")

        print("\n[2] Fix My Resume (Rewrites & Action Checklist):")
        print(main_sec["fix_my_resume"].model_dump_json(indent=2))

        print("\n[3] Important Features & Role Fit:")
        print(json.dumps(main_sec["important_features"], indent=2))

        print("\n=========================================================")
        print("SECTION 2: RESUME DATA (LINKS, ACHIEVEMENTS, RESPONSIBILITIES)")
        print("=========================================================")
        print(f"Extracted {resume_sec['char_count']} characters.")
        print("Extracted Links:", resume_sec["extracted_links"])
        print(resume_sec["structured_resume"].model_dump_json(indent=2))

        if open_links_flag:
            opened_urls = open_resume_links(resume_sec["extracted_links"])
            print("\nOpened in browser:", opened_urls)
    else:
        print(
            f"'{resume_path}' not found in {Path.cwd()}. "
            "Pass a file path (e.g. `python career_ai.py path\\to\\resume.docx`) or set `RESUME_PATH`."
        )