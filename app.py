import streamlit as st
import tempfile
import os

from analyzer import analyze_resume_for_user

st.set_page_config(
    page_title="AI Resume Analyzer",
    layout="centered"
)

st.title("Resume Analyzer")
st.write("Upload your resume to get ATS score, grammar score, skills, and suggestions.")

user_id = st.text_input("User ID / Email")

uploaded_file = st.file_uploader(
    "Upload Resume (PDF)",
    type=["pdf"]
)

if st.button("Analyze Resume"):
    if not user_id:
        st.error("Please enter User ID / Email")
    elif uploaded_file is None:
        st.error("Please upload a resume PDF")
    else:
        with st.spinner("Analyzing resume..."):
            with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
                tmp.write(uploaded_file.read())
                temp_path = tmp.name

            result = analyze_resume_for_user(user_id, temp_path)

            os.remove(temp_path)

        st.success("Analysis complete")

        new_eval = result["new_evaluation"]

        col1, col2 = st.columns(2)
        col1.metric("ATS Score", f"{new_eval['ATS_Score']:.2f}")
        col2.metric("Grammar Score", new_eval["Grammar_Score"])

        st.subheader("Extracted Skills")
        st.write(", ".join(new_eval.get("Skills", [])))

        st.subheader("Strengths")
        strengths = new_eval.get("Strengths", [])
        if strengths:
            for s in strengths:
                st.success(s)
        else:
            st.info("No major strengths detected")

        st.subheader("Recommended Improvements")
        improvements = new_eval.get("Improvements", [])
        if improvements:
            for i in improvements:
                st.warning(i)
        else:
            st.success("No improvements needed!")

        st.subheader("Progress Since Last Upload")

        previous_changes = result.get("previous_changes_done", [])
        remaining_changes = result.get("remaining_changes", [])

        if previous_changes:
            st.write("Improvements completed:")
            for p in previous_changes:
                st.success(p)
        else:
            st.info("No previous improvements found")

        if remaining_changes:
            st.write("Still pending:")
            for r in remaining_changes:
                st.warning(r)
