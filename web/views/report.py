"""9. Report: the written report, downloadable once it is in the repository."""

import store
import streamlit as st
import ui

PAGE = "report"


def render() -> None:
    """Draw this page."""
    ui.header(
        "Section 9 · Report",
        "The written report",
        "Question, related work, method, results, error analysis, limits and ethics, in 5 to 10 pages.",
    )
    ui.section(PAGE, "s9-1")
    if store.REPORT.exists():
        st.download_button("Download the report (PDF)", store.REPORT.read_bytes(), "report.pdf", "application/pdf")
        return
    ui.callout(
        "The report is not in the repository yet. Once <code>report.pdf</code> is added at the root of the "
        "project, it appears here with a download button.",
        warn=True,
    )
    st.markdown(
        "Planned structure: abstract · introduction · related work (14 papers) · method · experiments · "
        "results · error analysis · discussion, limitations and ethics · conclusion and future work."
    )
