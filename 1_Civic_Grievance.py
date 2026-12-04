import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st

from common import analytics_store
from common.ui import api_key_sidebar
from common.utils import check_rate_limit
from problem_1_civic_grievance.backend.grievance_service import (
    AUTHORITY_OPTIONS,
    GrievanceError,
    analyze_grievance,
)
from problem_1_civic_grievance.backend.pdf_utils import build_complaint_pdf

st.set_page_config(page_title="Civic Grievance Reporter", page_icon="🏙️", layout="centered")

DEMO_LIMIT, DEMO_WINDOW_S = 5, 600  # shared-key requests per session per 10 minutes

key_ok, user_key = api_key_sidebar("civic")

st.title("🏙️ Multimodal Civic Grievance Reporter")
st.write(
    "Upload a photo/document, record a voice note, or type a description of the civic issue "
    "in any language (Hindi, Bengali, English…). The system triages it and drafts a formal complaint letter."
)
st.caption(
    "🔒 Phone, e-mail, Aadhaar and PAN numbers are masked before text reaches the AI, "
    "and photo metadata (including GPS) is removed."
)

with st.form(key="grievance_form"):
    authority_label = st.selectbox("Select Authority / Jurisdiction Level:", list(AUTHORITY_OPTIONS))
    location = st.text_input(
        "Location (recommended):",
        placeholder="Landmark, road, ward, city - e.g. Central Market crossing, MG Road, Ward 12, Kharagpur",
        max_chars=200,
    )
    user_text = st.text_area(
        "Describe the problem (optional if you upload a photo):",
        placeholder="e.g., Large waterlogged pothole; two-wheelers have been slipping for the last week.",
        max_chars=3000,
    )
    uploaded_file = st.file_uploader("Upload Image or Document Reference:", type=["jpg", "jpeg", "png", "webp", "pdf"])
    recorded_audio = st.audio_input("Or record a voice note (optional)") if hasattr(st, "audio_input") else None
    submitted = st.form_submit_button("Generate Complaint Letter", type="primary")

if submitted:
    if not key_ok:
        st.error("❌ Please fix or remove the invalid API key in the sidebar.")
    elif not (uploaded_file or recorded_audio or user_text.strip() or location.strip()):
        st.warning("⚠️ Please provide a photo/document, a voice note or a text description.")
    else:
        wait = 0 if user_key else check_rate_limit(st.session_state, "civic_calls", DEMO_LIMIT, DEMO_WINDOW_S)
        if wait:
            st.warning(f"⏳ Demo-key limit reached. Try again in about {wait} s, or add your own Gemini key in the sidebar.")
        else:
            with st.spinner("Analysing your submission and drafting the letter…"):
                try:
                    result = analyze_grievance(
                        text=user_text,
                        location=location,
                        authority_choice=authority_label,
                        file_bytes=uploaded_file.getvalue() if uploaded_file else None,
                        file_name=uploaded_file.name if uploaded_file else None,
                        file_mime=uploaded_file.type if uploaded_file else None,
                        audio_bytes=recorded_audio.getvalue() if recorded_audio else None,
                        audio_mime=getattr(recorded_audio, "type", None) or "audio/wav",
                        api_key=user_key,
                    )
                    st.session_state["civic_result"] = result
                    st.session_state["civic_letter_edit"] = result["complaint_letter"]
                    st.session_state["civic_logged"] = False
                except GrievanceError as exc:
                    st.session_state.pop("civic_result", None)
                    st.error(f"❌ {exc}")
                except Exception:
                    st.session_state.pop("civic_result", None)
                    st.error("❌ Something went wrong while processing your submission. Please try again.")

# Results live in session_state so they survive the rerun triggered by the download buttons.
res = st.session_state.get("civic_result")
if res:
    if not res["is_civic_issue"]:
        st.error(f"🚫 {res['rejection_reason']}")
    else:
        if res["urgency"] == "CRITICAL":
            st.error(
                "🚨 **This may be life-threatening.** If anyone is in immediate danger, call **112** "
                "(India's emergency number) now. This tool only drafts a complaint; it does not alert any authority."
            )

        st.success(f"✅ Complaint drafted — Reference No. **{res['reference_no']}**")

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Category", res["category"].replace("_", " ").title())
        c2.metric("Authority", res["authority_level"].title())
        c3.metric("Urgency", res["urgency"].title())
        c4.metric("AI confidence", f"{res['confidence']:.0%}")

        if res["suggested_department"] or res["authority_rationale"]:
            st.caption(f"📍 {res['suggested_department']} — {res['authority_rationale']}".strip(" —"))
        if res.get("urgency_escalated"):
            st.caption("⬆️ Urgency was raised automatically because your description mentions a life-safety hazard.")
        if res["needs_human_review"]:
            st.warning("👀 Low confidence or unclear location — please review the category, authority and letter carefully before sending.")
        if res.get("unverified_figures"):
            st.warning(
                "🔢 **Please verify these figures in the letter.** They were not in your text "
                "(they may be estimates from the photo): " + ", ".join(res["unverified_figures"])
            )
        if res["missing_information"]:
            st.info("**Adding these details would strengthen your complaint:**\n\n" + "\n".join(f"- {m}" for m in res["missing_information"]))
        if res["citizen_summary"]:
            st.markdown(f"**Summary:** {res['citizen_summary']}")

        notes = []
        if res["pii_redactions"]:
            notes.append("masked " + ", ".join(f"{n}× {k.lower()}" for k, n in res["pii_redactions"].items()))
        if res["metadata_stripped"]:
            notes.append("removed photo metadata")
        if notes:
            st.caption("🔒 Privacy: " + "; ".join(notes) + ".")

        st.markdown("### 📄 Formal Complaint Letter (editable)")
        edited = st.text_area("Edit before downloading:", key="civic_letter_edit", height=450, label_visibility="collapsed")
        st.caption(
            f"AI-drafted in {res['processing_ms'] / 1000:.1f} s: verify all facts, fill the placeholders, "
            "and note this is not legal advice."
        )

        d1, d2 = st.columns(2)
        d1.download_button(
            "📥 Download Letter (PDF)",
            data=build_complaint_pdf(edited, res["reference_no"]),
            file_name=f"{res['reference_no']}_Complaint_Letter.pdf",
            mime="application/pdf",
            use_container_width=True,
        )
        d2.download_button(
            "🧾 Download Triage (JSON)",
            data=json.dumps({k: v for k, v in res.items() if k != "complaint_letter"}, indent=2, ensure_ascii=False),
            file_name=f"{res['reference_no']}_triage.json",
            mime="application/json",
            use_container_width=True,
        )

        log_it = st.checkbox(
            "Add anonymised statistics (category, authority, urgency, confidence only) to the analytics dashboard",
            value=True,
        )
        if log_it and not st.session_state.get("civic_logged"):
            analytics_store.log_record(res)
            st.session_state["civic_logged"] = True
