import html
import re
from typing import Literal, TypedDict

import streamlit as st
from langchain.agents import create_agent
from langchain_core.messages import ToolMessage
from langchain_core.tools import tool
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field

from common import (
    DEFAULT_CHAT_MODEL,
    DEFAULT_EMBEDDING_MODEL,
    get_llm,
    load_resume_documents,
    make_store,
    normalize_text,
)
from tailor import (
    build_resume_pdf,
    generate_tailored_resume,
    render_resume_markdown,
)

SAMPLE_JD = """AI Engineer (NLP & Agents)
- Strong Python skills with production APIs (FastAPI or Flask) built for scale and latency.
- Hands-on experience with RAG: embeddings, vector databases (ChromaDB, Pinecone, or FAISS), and retrieval quality.
- Experience building agentic AI workflows using LangGraph or LangChain.
- Familiarity with prompt engineering, structured outputs, and LLM evaluation metrics.
- Nice to have: Docker, cloud deployment (AWS/GCP), and Streamlit or React dashboards."""

CUSTOM_CSS = """
<style>
    .hero-card {
        background: linear-gradient(135deg, #131D33 0%, #0F2A3A 60%, #0D3B44 100%);
        border: 1px solid rgba(45, 212, 191, 0.28);
        border-radius: 16px;
        padding: 1.4rem 1.8rem;
        margin-bottom: 1.4rem;
    }
    .hero-title {
        font-size: 2rem;
        font-weight: 700;
        color: #F8FAFC;
        margin: 0 0 0.35rem 0;
        letter-spacing: -0.02em;
    }
    .hero-subtitle {
        font-size: 0.98rem;
        color: #CBD5E1;
        margin: 0;
    }
    .accent-text {
        color: #2DD4BF;
    }
    .score-banner {
        display: inline-block;
        padding: 0.25rem 0.75rem;
        border-radius: 999px;
        font-size: 0.85rem;
        font-weight: 600;
        margin-bottom: 0.75rem;
    }
    .score-strong {
        background: rgba(16, 185, 129, 0.16);
        color: #6EE7B7;
        border: 1px solid rgba(16, 185, 129, 0.45);
    }
    .score-mid {
        background: rgba(245, 158, 11, 0.16);
        color: #FCD34D;
        border: 1px solid rgba(245, 158, 11, 0.45);
    }
    .score-low {
        background: rgba(244, 63, 94, 0.16);
        color: #FDA4AF;
        border: 1px solid rgba(244, 63, 94, 0.45);
    }
    .skill-card {
        background: #131D33;
        border-radius: 12px;
        padding: 0.8rem 1rem;
        margin-bottom: 0.65rem;
        border: 1px solid rgba(148, 163, 184, 0.16);
        border-left-width: 4px;
    }
    .skill-matched {
        border-left-color: #10B981;
    }
    .skill-missing {
        border-left-color: #F43F5E;
    }
    .skill-header {
        display: flex;
        justify-content: space-between;
        align-items: center;
        gap: 0.5rem;
        flex-wrap: wrap;
    }
    .skill-name {
        font-weight: 600;
        color: #F1F5F9;
        font-size: 0.96rem;
    }
    .badge {
        font-size: 0.72rem;
        font-weight: 600;
        padding: 0.15rem 0.5rem;
        border-radius: 999px;
        text-transform: uppercase;
        letter-spacing: 0.03em;
    }
    .badge-must {
        background: rgba(45, 212, 191, 0.15);
        color: #5EEAD4;
        border: 1px solid rgba(45, 212, 191, 0.35);
    }
    .badge-nice {
        background: rgba(148, 163, 184, 0.16);
        color: #CBD5E1;
        border: 1px solid rgba(148, 163, 184, 0.35);
    }
    .skill-evidence {
        margin-top: 0.35rem;
        font-size: 0.85rem;
        color: #94A3B8;
        font-style: italic;
    }
</style>
"""


# Structured output schemas for LLM calls
class RequirementItem(BaseModel):
    name: str = Field(description="Short skill or requirement name (1-4 words).")
    priority: Literal["must-have", "nice-to-have"] = Field(
        description="Use 'must-have' for core/required skills and 'nice-to-have' for optional/preferred skills."
    )


class Requirements(BaseModel):
    skills: list[RequirementItem] = Field(
        description="Most important distinct skills or requirements extracted from the job description."
    )


class Verdict(BaseModel):
    matched: bool = Field(
        description="True only if the retrieved resume lines clearly demonstrate the skill."
    )
    evidence: str = Field(
        description="Exact short quote from the resume lines proving the match, or empty string if missing."
    )


# Shared state passed across LangGraph nodes
class AnalysisState(TypedDict):
    job: str
    max_skills: int
    skills: list[dict]
    retrieved: list[dict]
    results: list[dict]
    score: int
    tool_trace: dict
    advice: str


# The single tool used by the agent part of the workflow
@tool
def calculate_match_score(
    matched_must_have: int,
    total_must_have: int,
    matched_nice_to_have: int,
    total_nice_to_have: int,
) -> int:
    """Calculate a weighted percentage match score (0-100). Must-have skills count 2x and nice-to-have skills count 1x."""
    total_must = max(0, total_must_have)
    total_nice = max(0, total_nice_to_have)
    matched_must = max(0, min(matched_must_have, total_must))
    matched_nice = max(0, min(matched_nice_to_have, total_nice))

    total_weight = (2 * total_must) + total_nice
    if total_weight <= 0:
        return 0
    earned_weight = (2 * matched_must) + matched_nice
    return round(100 * earned_weight / total_weight)


def _message_text(message) -> str:
    """Safely extract plain text from a LangChain message across string or block formats."""
    content = getattr(message, "content", "")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and item.get("text"):
                parts.append(str(item["text"]))
        return "\n".join(parts)
    return str(content)


def _dedupe_skills(items: list[RequirementItem], limit: int) -> list[dict]:
    seen = set()
    cleaned = []
    for item in items:
        name = item.name.strip()
        key = name.lower()
        if name and key not in seen:
            seen.add(key)
            cleaned.append({"name": name, "priority": item.priority})
        if len(cleaned) >= limit:
            break
    return cleaned


def _score_label(score: int) -> tuple[str, str]:
    if score >= 80:
        return "Strong Match", "score-strong"
    if score >= 55:
        return "Moderate Fit", "score-mid"
    return "Needs Tailoring", "score-low"


def _build_markdown_report(result: dict, filename: str) -> str:
    score = result.get("score", 0)
    results = result.get("results", [])
    matched = [r for r in results if r["matched"]]
    missing = [r for r in results if not r["matched"]]
    label, _ = _score_label(score)

    lines = [
        "# Resume Analysis Report",
        "",
        f"- **Resume:** {filename}",
        f"- **Weighted Match Score:** {score}% ({label})",
        f"- **Matched:** {len(matched)} / {len(results)}",
        "- **Weighting:** Must-have = 2x, Nice-to-have = 1x",
        "",
        "## Matched Skills",
    ]
    if matched:
        for item in matched:
            evidence = f' — *"{item["evidence"]}"*' if item["evidence"] else ""
            lines.append(f"- **{item['skill']}** (`{item['priority']}`){evidence}")
    else:
        lines.append("- None")

    lines.extend(["", "## Missing Skills"])
    if missing:
        for item in missing:
            lines.append(f"- **{item['skill']}** (`{item['priority']}`)")
    else:
        lines.append("- None")

    lines.extend(["", "## Improvement Suggestions"])
    lines.append(result.get("advice") or "Strong match! All extracted requirements are covered.")
    return "\n".join(lines) + "\n"


def _render_skill_card(item: dict, matched: bool) -> None:
    card_cls = "skill-matched" if matched else "skill-missing"
    badge_cls = "badge-must" if item["priority"] == "must-have" else "badge-nice"
    safe_name = html.escape(item["skill"])
    safe_priority = html.escape(item["priority"])
    evidence_html = ""
    if matched and item.get("evidence"):
        safe_evidence = html.escape(item["evidence"])
        evidence_html = f'<div class="skill-evidence">Evidence: &ldquo;{safe_evidence}&rdquo;</div>'

    st.markdown(
        f"""
        <div class="skill-card {card_cls}">
            <div class="skill-header">
                <span class="skill-name">{safe_name}</span>
                <span class="badge {badge_cls}">{safe_priority}</span>
            </div>
            {evidence_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def build_graph(store, llm):
    """Build the 5-step LangGraph workflow:
    extract -> retrieve -> evaluate -> calculate (agent tool) -> suggest (if < 100%)
    """

    def extract(state: AnalysisState) -> dict:
        if state.get("skills"):
            return {"skills": state["skills"]}
        limit = state["max_skills"]
        prompt = (
            f"Extract the {limit} most important distinct technical skills, tools, or "
            "qualifications from this job description. Keep each name short (1-4 words). "
            "Classify each item as 'must-have' (core/required) or 'nice-to-have' (optional/preferred).\n\n"
            f"Job description:\n{state['job']}"
        )
        out = llm.with_structured_output(Requirements).invoke(prompt)
        return {"skills": _dedupe_skills(out.skills, limit)}

    def retrieve(state: AnalysisState) -> dict:
        retrieved = []
        for skill_item in state["skills"]:
            docs = store.similarity_search(skill_item["name"], k=3)
            lines = "\n".join(doc.page_content.strip() for doc in docs if doc.page_content.strip())
            retrieved.append(
                {
                    "skill": skill_item["name"],
                    "priority": skill_item["priority"],
                    "lines": lines,
                }
            )
        return {"retrieved": retrieved}

    def evaluate(state: AnalysisState) -> dict:
        results = []
        for item in state["retrieved"]:
            skill = item["skill"]
            lines = item["lines"] or "(no matching lines retrieved)"
            prompt = (
                f"Skill / requirement: {skill}\n"
                f"Retrieved resume lines:\n{lines}\n\n"
                "Determine whether these resume lines clearly demonstrate the skill. "
                "Set matched=True only with clear proof and quote the exact supporting phrase "
                "in evidence. Otherwise set matched=False and leave evidence empty."
            )
            verdict = llm.with_structured_output(Verdict).invoke(prompt)
            results.append(
                {
                    "skill": skill,
                    "priority": item["priority"],
                    "matched": verdict.matched,
                    "evidence": verdict.evidence.strip() if verdict.matched else "",
                    "lines": item["lines"],
                }
            )
        return {"results": results}

    def calculate(state: AnalysisState) -> dict:
        results = state["results"]
        total_must = sum(1 for r in results if r["priority"] == "must-have")
        matched_must = sum(1 for r in results if r["priority"] == "must-have" and r["matched"])
        total_nice = sum(1 for r in results if r["priority"] == "nice-to-have")
        matched_nice = sum(1 for r in results if r["priority"] == "nice-to-have" and r["matched"])

        tool_args = {
            "matched_must_have": matched_must,
            "total_must_have": total_must,
            "matched_nice_to_have": matched_nice,
            "total_nice_to_have": total_nice,
        }

        agent = create_agent(
            llm,
            tools=[calculate_match_score],
            system_prompt=(
                "You are a scoring agent. Always call the calculate_match_score tool once "
                "using the exact counts provided, then briefly state the weighted score."
            ),
        )
        out = agent.invoke(
            {
                "messages": [
                    (
                        "user",
                        "Compute the weighted resume match score for "
                        f"matched_must_have={matched_must}, total_must_have={total_must}, "
                        f"matched_nice_to_have={matched_nice}, total_nice_to_have={total_nice}.",
                    )
                ]
            }
        )

        score = None
        used_fallback = False

        for msg in out.get("messages", []):
            if getattr(msg, "tool_calls", None):
                for call in msg.tool_calls:
                    if call.get("name") == "calculate_match_score":
                        tool_args = call.get("args", tool_args)
            if isinstance(msg, ToolMessage) and msg.name == "calculate_match_score":
                try:
                    score = int(str(msg.content).strip())
                except ValueError:
                    pass

        if score is None:
            score = calculate_match_score.invoke(tool_args)
            used_fallback = True

        summary = _message_text(out["messages"][-1]) if out.get("messages") else f"Match score: {score}%"
        return {
            "score": score,
            "tool_trace": {
                "tool": "calculate_match_score",
                "args": tool_args,
                "output": score,
                "summary": summary,
                "used_fallback": used_fallback,
            },
        }

    def suggest(state: AnalysisState) -> dict:
        missing_must = [r["skill"] for r in state["results"] if not r["matched"] and r["priority"] == "must-have"]
        missing_nice = [r["skill"] for r in state["results"] if not r["matched"] and r["priority"] == "nice-to-have"]
        matched = [r["skill"] for r in state["results"] if r["matched"]]
        prompt = (
            "You are a concise, honest career coach.\n"
            f"Weighted match score: {state['score']}% (must-have skills count 2x, nice-to-have 1x)\n"
            f"Matched skills: {', '.join(matched) if matched else 'None'}\n"
            f"Missing must-have skills: {', '.join(missing_must) if missing_must else 'None'}\n"
            f"Missing nice-to-have skills: {', '.join(missing_nice) if missing_nice else 'None'}\n\n"
            "Job description:\n"
            f"{state['job']}\n\n"
            "Give 3-5 short, practical bullet points prioritizing missing must-have skills first. "
            "Never tell the candidate to invent experience they do not have."
        )
        response = llm.invoke(prompt)
        return {"advice": _message_text(response)}

    graph = StateGraph(AnalysisState)
    graph.add_node("extract", extract)
    graph.add_node("retrieve", retrieve)
    graph.add_node("evaluate", evaluate)
    graph.add_node("calculate", calculate)
    graph.add_node("suggest", suggest)

    graph.add_edge(START, "extract")
    graph.add_edge("extract", "retrieve")
    graph.add_edge("retrieve", "evaluate")
    graph.add_edge("evaluate", "calculate")
    graph.add_conditional_edges(
        "calculate",
        lambda s: "suggest" if s["score"] < 100 else END,
        {"suggest": "suggest", END: END},
    )
    graph.add_edge("suggest", END)

    return graph.compile()


def _load_sample_jd() -> None:
    st.session_state["job_description"] = SAMPLE_JD


def main() -> None:
    st.set_page_config(page_title="Resume Analyser", page_icon="📄", layout="wide")
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

    st.markdown(
        """
        <div class="hero-card">
            <div class="hero-title">Resume <span class="accent-text">Analyser</span></div>
            <p class="hero-subtitle">
                Upload a resume and paste a job description to get a weighted match score,
                evidence-backed skill breakdown, and honest improvement suggestions.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.sidebar:
        st.header("Settings")
        max_skills = st.slider("Requirements to extract", min_value=3, max_value=12, value=6)
        st.caption("Weighted scoring: **must-have = 2x**, **nice-to-have = 1x**")
        st.divider()
        st.subheader("Pipeline")
        st.markdown(
            "1. **Extract** skills + priority\n"
            "2. **Retrieve** lines (ChromaDB RAG)\n"
            "3. **Evaluate** matched vs missing\n"
            "4. **Calculate** weighted score (`@tool`)\n"
            "5. **Suggest** improvements (< 100%)\n"
            "6. **Tailor** honest PDF resume (optional)"
        )
        st.divider()
        st.caption(f"Chat model: `{DEFAULT_CHAT_MODEL}`")
        st.caption(f"Embedding model: `{DEFAULT_EMBEDDING_MODEL}`")
        st.caption("Cloud Gemini chosen over local Ollama for faster CPU inference and reliable tool calling.")

    col_left, col_right = st.columns(2, gap="large")
    with col_left:
        uploaded_file = st.file_uploader("Upload resume (PDF or TXT)", type=["pdf", "txt"])
    with col_right:
        jd_header, jd_btn = st.columns([3, 1])
        with jd_header:
            st.markdown("**Job description**")
        with jd_btn:
            st.button("Load sample JD", on_click=_load_sample_jd, use_container_width=True)
        job_description = st.text_area(
            "Job description",
            key="job_description",
            height=175,
            label_visibility="collapsed",
            placeholder="Paste the full job description here...",
        )

    if st.button("Analyse Resume", type="primary"):
        cleaned_job = normalize_text(job_description or "")
        if not uploaded_file:
            st.warning("Please upload a resume file (PDF or TXT).")
            st.stop()
        if not cleaned_job:
            st.warning("Please paste a job description (or click **Load sample JD**).")
            st.stop()

        store = None
        try:
            with st.spinner("Normalizing text, indexing in ChromaDB, and running LangGraph workflow..."):
                llm = get_llm()
                documents = load_resume_documents(uploaded_file)
                if not any(doc.page_content.strip() for doc in documents):
                    st.error("No readable text found. Use a text-based PDF or TXT file, not a scanned image.")
                    st.stop()

                store = make_store(documents)
                app = build_graph(store, llm)
                original_text = "\n\n".join(
                    normalize_text(doc.page_content) for doc in documents if doc.page_content.strip()
                )
                result = app.invoke(
                    {
                        "job": cleaned_job,
                        "max_skills": max_skills,
                        "skills": [],
                        "advice": "",
                    }
                )
                st.session_state["analysis_result"] = result
                st.session_state["analysis_filename"] = uploaded_file.name
                st.session_state["original_resume_text"] = original_text
                st.session_state["job_description_used"] = cleaned_job
                st.session_state.pop("tailored_resume", None)
                st.session_state.pop("tailored_md", None)
                st.session_state.pop("tailored_pdf", None)
                st.session_state.pop("tailored_pdf_error", None)
                st.session_state.pop("tailored_score", None)
        except Exception as exc:
            st.error(f"Analysis failed: {exc}")
            st.stop()
        finally:
            if store is not None:
                try:
                    store.delete_collection()
                except Exception:
                    pass

    result = st.session_state.get("analysis_result")
    if result:
        filename = st.session_state.get("analysis_filename", "resume")
        results = result.get("results", [])
        matched = [r for r in results if r["matched"]]
        missing = [r for r in results if not r["matched"]]
        score = result.get("score", 0)
        label, label_cls = _score_label(score)

        st.divider()
        header_col, dl_col = st.columns([4, 1])
        with header_col:
            st.markdown(
                f'<span class="score-banner {label_cls}">{label} &middot; {score}%</span>',
                unsafe_allow_html=True,
            )
        with dl_col:
            st.download_button(
                "Download Report (.md)",
                data=_build_markdown_report(result, filename),
                file_name="resume_analysis_report.md",
                mime="text/markdown",
                use_container_width=True,
            )

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Weighted Score", f"{score}%")
        m2.metric("Matched", len(matched))
        m3.metric("Missing", len(missing))
        m4.metric("Must-Have Matched", f"{sum(1 for r in matched if r['priority'] == 'must-have')}/{sum(1 for r in results if r['priority'] == 'must-have')}")
        st.progress(min(max(score, 0), 100) / 100)

        res_left, res_right = st.columns(2, gap="large")
        with res_left:
            st.subheader("Matched Skills")
            if matched:
                for item in matched:
                    _render_skill_card(item, matched=True)
            else:
                st.info("No requirements matched strongly.")

        with res_right:
            st.subheader("Missing Skills")
            if missing:
                for item in missing:
                    _render_skill_card(item, matched=False)
            else:
                st.success("Every extracted requirement matched your resume!")

        st.subheader("Suggestions")
        if result.get("advice"):
            with st.container(border=True):
                st.markdown(result["advice"])
        else:
            st.success("Strong match! All extracted requirements are covered in your resume.")

        st.divider()
        st.subheader("Generate Tailored Resume (PDF)")
        st.caption(
            "Rewrites and reorders your existing resume to match the job description — "
            "never invents experience, metrics, or missing skills."
        )

        if st.button("Generate Tailored PDF", type="primary"):
            original_text = st.session_state.get("original_resume_text", "")
            used_job = st.session_state.get("job_description_used", "")
            if not original_text or not used_job:
                st.warning("Run **Analyse Resume** first.")
            else:
                try:
                    with st.spinner("Tailoring your resume and building PDF..."):
                        llm = get_llm()
                        tailored = generate_tailored_resume(
                            llm=llm,
                            original_resume_text=original_text,
                            job_description=used_job,
                            matched_skills=[r["skill"] for r in matched],
                            missing_skills=[r["skill"] for r in missing],
                        )
                        tailored_md = render_resume_markdown(tailored)
                        st.session_state["tailored_resume"] = tailored
                        st.session_state["tailored_md"] = tailored_md
                        st.session_state.pop("tailored_score", None)
                        try:
                            st.session_state["tailored_pdf"] = build_resume_pdf(tailored)
                            st.session_state.pop("tailored_pdf_error", None)
                        except ImportError as pdf_err:
                            st.session_state.pop("tailored_pdf", None)
                            st.session_state["tailored_pdf_error"] = str(pdf_err)
                except Exception as exc:
                    st.error(f"Could not generate tailored resume: {exc}")

        tailored = st.session_state.get("tailored_resume")
        if tailored:
            tailored_md = st.session_state.get("tailored_md", "")
            tailored_pdf = st.session_state.get("tailored_pdf")
            pdf_error = st.session_state.get("tailored_pdf_error")
            safe_slug = re.sub(r"[^a-zA-Z0-9]+", "_", tailored.full_name or "resume").strip("_").lower() or "resume"

            if pdf_error:
                st.warning(pdf_error)

            btn_cols = st.columns(3)
            with btn_cols[0]:
                if tailored_pdf:
                    st.download_button(
                        "Download Tailored PDF",
                        data=tailored_pdf,
                        file_name=f"{safe_slug}_tailored.pdf",
                        mime="application/pdf",
                        type="primary",
                        use_container_width=True,
                    )
                else:
                    st.button("PDF unavailable", disabled=True, use_container_width=True)
            with btn_cols[1]:
                st.download_button(
                    "Download Markdown (.md)",
                    data=tailored_md,
                    file_name=f"{safe_slug}_tailored.md",
                    mime="text/markdown",
                    use_container_width=True,
                )
            with btn_cols[2]:
                if st.button("Compare Score (Before vs After)", use_container_width=True):
                    rescore_store = None
                    try:
                        with st.spinner("Re-scoring tailored resume against the same JD requirements..."):
                            llm = get_llm()
                            rescore_store = make_store(tailored_md)
                            rescore_app = build_graph(rescore_store, llm)
                            rescore_out = rescore_app.invoke(
                                {
                                    "job": st.session_state.get("job_description_used", ""),
                                    "max_skills": len(result.get("skills", [])) or 6,
                                    "skills": result.get("skills", []),
                                    "advice": "",
                                }
                            )
                            st.session_state["tailored_score"] = rescore_out.get("score", 0)
                    except Exception as exc:
                        st.error(f"Re-scoring failed: {exc}")
                    finally:
                        if rescore_store is not None:
                            try:
                                rescore_store.delete_collection()
                            except Exception:
                                pass

            new_score = st.session_state.get("tailored_score")
            if new_score is not None:
                delta = new_score - score
                c1, c2 = st.columns(2)
                c1.metric("Original Score", f"{score}%")
                c2.metric("Tailored Score", f"{new_score}%", delta=f"{delta:+d}%")
                st.caption("Evaluated against the exact same extracted JD requirements for a fair comparison.")

            change_left, change_right = st.columns(2, gap="large")
            with change_left:
                with st.container(border=True):
                    st.markdown("**What changed**")
                    if tailored.changes_made:
                        for note in tailored.changes_made:
                            st.markdown(f"- {note}")
                    else:
                        st.caption("No summary notes returned.")
            with change_right:
                with st.container(border=True):
                    st.markdown("**Excluded missing skills (not fabricated)**")
                    if tailored.missing_skills_note:
                        for note in tailored.missing_skills_note:
                            st.markdown(f"- {note}")
                    else:
                        st.caption("No missing skills excluded.")

            with st.expander("Preview tailored resume"):
                st.markdown(tailored_md)

        with st.expander("Workflow trace (RAG & weighted scoring tool)"):
            trace = result.get("tool_trace", {})
            if trace:
                st.markdown(f"**Scoring tool:** `{trace.get('tool')}`")
                st.json({"args": trace.get("args"), "output": trace.get("output")})
                if trace.get("used_fallback"):
                    st.caption("Note: Tool output was invoked via fallback because the model skipped the tool call.")

            st.markdown("**Retrieved resume lines per requirement:**")
            for item in results:
                status = "Matched" if item["matched"] else "Missing"
                st.markdown(f"**{item['skill']}** (`{item['priority']}`, {status})")
                st.code(item["lines"] or "(no matching lines retrieved)", language=None)


if __name__ == "__main__":
    main()
