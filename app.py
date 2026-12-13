"""Streamlit entry point for Campus Notice Q&A."""

from collections import Counter
from html import escape
import json
from pathlib import Path

import streamlit as st

from campus_qa.answers import Answer, assemble_answer, assemble_requests
from campus_qa.embedding import MiniLM
from campus_qa.generation import Claim, LocalModel, configured_port, generate
from campus_qa.notices import InvalidCorpus, Passage, approved_source_url, conflicting_keys, load_notices
from campus_qa.questions import MAX_QUERY_LENGTH, InvalidQuestion, Request, clean_question
from campus_qa.retrieval import TOP_K, BM25Retriever, DenseRetriever, ranked_search
from campus_qa.telemetry import Timings

EXAMPLES = (
    ("Single notice", "What is the deadline to apply for a library card?"),
    ("Two notices", "When does hostel registration close, and what documents do I need?"),
    ("Partial answer", "When does hostel registration close, and how much is the fee?"),
)
CHECKLIST_SECTIONS = (
    ("deadline", "Deadline", None),
    ("documents", "Required documents", "I gathered the required documents"),
    ("steps", "Registration steps", "I completed the registration steps"),
)
NOTICE_FILTERS = {
    "deadline": "Deadlines",
    "documents": "Documents",
    "steps": "Steps",
    "location": "Locations",
    "date": "Dates",
    "fee": "Fees",
}
APP_DIR = Path(__file__).resolve().parent
RETRIEVAL_SETTINGS = json.loads((APP_DIR / "data" / "retrieval_settings.json").read_text(encoding="utf-8"))

HERO = """
<header class="site-header" id="top">
    <a class="wordmark" href="#top">Atrisi<span>.</span></a>
    <nav aria-label="Main navigation">
        <a href="#notice-tools">Ask &amp; prepare</a>
        <a href="#notices">Archive</a>
        <a href="#evaluation">Evaluation</a>
    </nav>
</header>
<section class="campus-hero" aria-labelledby="campus-title">
    <div class="hero-copy">
        <p class="section-label">Student services</p>
        <h1 id="campus-title">Campus Notice Q&amp;A</h1>
        <p class="hero-intro">Find deadlines, required documents, and next steps in the campus notice archive.</p>
        <div class="hero-actions">
            <a class="hero-primary" href="#notice-tools">Find an answer <span aria-hidden="true">↗</span></a>
            <a class="hero-secondary" href="#notices">Browse notices <span aria-hidden="true">↓</span></a>
        </div>
    </div>
    <div class="hero-image" aria-hidden="true"></div>
</section>
"""


@st.cache_resource
def notice_index():
    passages = load_notices()
    return BM25Retriever(passages), conflicting_keys(passages)


@st.cache_resource(show_spinner=False)
def semantic_index() -> DenseRetriever | None:
    try:
        bm25, _ = notice_index()
        return DenseRetriever(bm25.passages, MiniLM())
    except Exception:
        # A failed cold start can still serve the bundled corpus via BM25.
        return None


def fill_example(question: str) -> None:
    st.session_state.question = question
    st.session_state.run_example = True


def show_passage(passage: Passage) -> None:
    st.text(f"{passage.id} · {passage.title}")
    label = "Source notice" if passage.source_url else "Sample notice"
    st.text(f"{label} · {passage.published:%d %B %Y}")
    st.text(passage.excerpt)
    if source := approved_source_url(passage.source_url):
        st.link_button(f"Open source for {passage.id}", source)


def show_answer(question: str, answer: Answer, generated: tuple[Claim, ...] = ()) -> None:
    st.header("Answer")
    st.text(question)
    if generated:
        for claim in generated:
            st.text(f"{claim.text} [{claim.citation}]")
    else:
        for passage in answer.claims:
            st.text(f"{passage.excerpt} [{passage.id}]")
    for detail in answer.missing:
        if detail.conflicting:
            st.text(f"Not established because the notices disagree — {detail.wording}")
        elif detail.low_score:
            st.text(f"Withheld because the passage scored below the similarity threshold — {detail.wording}")
        else:
            st.text(f"Not established by the retrieved notices — {detail.wording}")

    if answer.claims:
        st.header("Supporting passages")
        for passage in answer.claims:
            with st.container(border=True):
                show_passage(passage)


def save_checklist_item(passage_id: str) -> None:
    completed = st.session_state.checklist_completed
    if st.session_state[f"checklist_{passage_id}"]:
        completed.add(passage_id)
    else:
        completed.discard(passage_id)


def show_checklist() -> None:
    st.header("Registration checklist")
    try:
        bm25, conflicts = notice_index()
    except InvalidCorpus:
        st.error("The notice collection is temporarily unavailable.")
        return

    topics = tuple(dict.fromkeys(passage.topic for passage in bm25.passages if passage.kind == "deadline"))
    if not topics:
        st.info("The sample notices do not contain a registration deadline.")
        return
    topic = st.selectbox("Registration or application", topics, format_func=str.capitalize)
    topic_passages = tuple(passage for passage in bm25.passages if passage.topic == topic)
    requests = tuple(Request(label, topic, kind) for kind, label, _ in CHECKLIST_SECTIONS)
    checklist = assemble_requests(requests, topic_passages, conflicts)
    claims = {passage.kind: passage for passage in checklist.claims}
    gaps = {detail.kind: detail for detail in checklist.missing}
    completed = st.session_state.setdefault("checklist_completed", set())

    actionable = {claims[kind].id for kind, _, task in CHECKLIST_SECTIONS if task and kind in claims}
    if actionable:
        count = len(actionable & completed)
        st.progress(count / len(actionable), text=f"{count} of {len(actionable)} preparation items complete")
    for kind, label, task in CHECKLIST_SECTIONS:
        with st.container(border=True):
            st.subheader(label)
            passage = claims.get(kind)
            if passage is None:
                if gaps[kind].conflicting:
                    st.text("The notices disagree on this detail.")
                else:
                    st.text("The sample notices do not establish this detail.")
                continue
            show_passage(passage)
            if task:
                st.checkbox(
                    task, value=passage.id in completed, key=f"checklist_{passage.id}",
                    on_change=save_checklist_item, args=(passage.id,),
                )


def show_question_form() -> None:
    generation_port = configured_port()
    with st.form("ask_notice", border=False):
        with st.container(key="question-row", horizontal=True, vertical_alignment="bottom"):
            question = st.text_input(
                "Your question", key="question", max_chars=MAX_QUERY_LENGTH,
                placeholder="When does registration close?",
                autocomplete="off",
            )
            ask = st.form_submit_button("Find answer", type="primary", width="content")
        use_generation = generation_port is not None and st.checkbox(
            "Summarize with the local model", key="use_generation",
        )
    with st.container(key="notice-examples", horizontal=True, vertical_alignment="center"):
        st.caption("Try an example")
        for label, example in EXAMPLES:
            st.button(label, help=example, on_click=fill_example, args=(example,))
    run_example = st.session_state.pop("run_example", False)
    if not (ask or run_example):
        return

    try:
        question = clean_question(question)
        bm25, conflicts = notice_index()
    except InvalidQuestion as error:
        st.warning(str(error))
        return
    except InvalidCorpus:
        st.error("The notice collection is temporarily unavailable.")
        return

    timings = Timings()
    with st.spinner("Finding supporting passages…"), timings.stage("request_total"):
        dense = semantic_index()
        try:
            rankings, scores = ranked_search(
                question, bm25, dense, timings, lexical_weight=RETRIEVAL_SETTINGS["lexical_weight"],
            )
        except Exception:
            if dense is None:
                raise
            dense = None
            rankings, scores = ranked_search(question, bm25, None, timings)
        threshold = RETRIEVAL_SETTINGS["confidence_threshold"]
        with timings.stage("assembly"):
            answer = assemble_answer(
                question, rankings["hybrid_reranked"][:TOP_K], conflicts, scores=scores, threshold=threshold,
            )
        draft = (
            generate(question, answer.claims, LocalModel(generation_port), timings)
            if use_generation and answer.claims else None
        )
    timings.log()
    if dense is None:
        st.caption("Search is using keyword matching while semantic search is unavailable.")
    st.caption(f"Answer status · {answer.state.value.capitalize()}")
    if scores is not None and answer.claims:
        weakest = min(scores[passage.id] for passage in answer.claims)
        st.caption(f"Lowest cited cosine similarity {weakest:.2f} · Minimum {threshold:.2f}")
    if draft:
        st.caption("Verified local summary" if draft.verified else "Source excerpts shown after verification fallback")
    show_answer(question, answer, draft.claims if draft and draft.verified else ())


def notice_card(passages: list[Passage]) -> str:
    notice = passages[0]
    excerpts = "".join(
        f'<div class="notice-excerpt"><p>{escape(passage.excerpt)}</p>'
        f'<span>{escape(passage.id)}</span></div>'
        for passage in passages
    )
    source = approved_source_url(notice.source_url)
    source_link = (
        f'<a href="{escape(source, quote=True)}" target="_blank" rel="noopener noreferrer">Open source notice ↗</a>'
        if source else ""
    )
    return f"""
    <details class="notice-card">
        <summary>
            <span class="notice-meta">
                <span>{escape(notice.topic.capitalize())}</span>
                <span>{notice.published:%d %b %Y}</span>
            </span>
            <span class="notice-title">{escape(notice.title)}</span>
            <span class="notice-card-footer">
                <span>{escape(notice.notice_id)}</span>
                <span class="notice-arrow" aria-hidden="true">↘</span>
            </span>
        </summary>
        <div class="notice-body">{excerpts}{source_link}</div>
    </details>
    """


@st.fragment
def show_notice_archive() -> None:
    st.html("""
        <header class="archive-header" id="notices">
            <div><p class="section-label">Campus archive</p><h2>All notices</h2></div>
            <p>Browse sample notices, newest first.</p>
        </header>
    """)
    try:
        passages = load_notices()
    except InvalidCorpus:
        st.error("The notice collection is temporarily unavailable.")
        return

    notices: dict[str, list[Passage]] = {}
    for passage in passages:
        notices.setdefault(passage.notice_id, []).append(passage)

    groups = sorted(notices.values(), key=lambda group: (group[0].published, group[0].notice_id), reverse=True)
    counts = Counter(kind for group in groups for kind in {passage.kind for passage in group})
    labels = {"all": f"All · {len(groups)}"}
    labels.update({kind: f"{label} · {counts[kind]}" for kind, label in NOTICE_FILTERS.items() if counts[kind]})
    selected = st.pills(
        "Filter notices by detail", tuple(labels), default="all", required=True, wrap=True,
        format_func=labels.__getitem__, label_visibility="collapsed",
    )
    cards = "".join(
        notice_card(group) for group in groups
        if selected in (None, "all") or any(passage.kind == selected for passage in group)
    )
    st.html(f'<div class="notice-grid">{cards}</div>')


def show_evaluation() -> None:
    report = json.loads((APP_DIR / "results" / "evaluation.json").read_text(encoding="utf-8"))
    stats = report["test"]
    names = {
        "bm25": "BM25",
        "semantic": "MiniLM semantic",
        "hybrid": "Hybrid",
        "hybrid_reranked": "Hybrid + reranker",
    }
    rows = "".join(
        f'<tr><th scope="row">{name}</th>'
        f'<td>{stats["ablation"][method]["recall_at_3"]:.1%}</td>'
        f'<td>{stats["ablation"][method]["mrr_at_12"]:.3f}</td>'
        f'<td>{stats["ablation"][method]["correctly_abstained"]:.0%}</td></tr>'
        for method, name in names.items()
    )
    st.html("""
        <header class="archive-header" id="evaluation">
            <h2>Evaluation</h2>
            <p>Fictional campus notice benchmark</p>
        </header>
    """)
    st.caption(
        f'{stats["questions"]} project-authored test questions after error analysis. '
        f'Retrieval metrics use {stats["with_gold_evidence"]} questions with gold passages. '
        f'Abstention uses {stats["must_abstain"]} questions that require withholding all claims.'
    )
    st.html(f"""
        <div class="benchmark-table">
        <table aria-label="Retrieval ablation">
            <thead><tr><th scope="col">Method</th><th scope="col">Recall@3</th>
            <th scope="col">MRR@12</th><th scope="col">Correctly abstained</th></tr></thead>
            <tbody>{rows}</tbody>
        </table>
        </div>
    """)
    pdf_study = json.loads((APP_DIR / "results" / "pdf-study.json").read_text(encoding="utf-8"))
    study = pdf_study["page_retrieval"]
    with st.expander("Conflict, generation, and public PDF results"):
        conflict = report["conflicts"]
        st.text(f'Conflict detection · {conflict["precision"]:.1%} precision, {conflict["recall"]:.1%} recall.')
        generation = report["generation"]
        if generation["cases"]:
            st.text(f'Local generation · {generation["verified"]}/{len(generation["cases"])} summaries passed verification.')
        if study:
            baseline = sum(row["recall_at_3"] for row in study["baseline"]) / len(study["baseline"])
            improved = sum(row["recall_at_3"] for row in study["improved"]) / len(study["improved"])
            st.text(f'Public PDFs · {pdf_study["indexed_documents"]} documents. Page Recall@3 improved from '
                    f'{baseline:.1%} to {improved:.1%} across {len(study["improved"])} questions.')


def main() -> None:
    st.set_page_config(page_title="Atrisi | Campus Notice Q&A", layout="wide")
    st.html(APP_DIR / "static" / "campus.css")
    st.html(HERO)
    st.html('<div id="notice-tools"></div>')
    with st.container(key="notice-tools"):
        view = st.radio("Notice tools", ("Ask a question", "Registration checklist"), horizontal=True,
                        label_visibility="collapsed")
        st.caption("Fictional notices for demonstration. Leave personal information out of your question.")
        if view == "Registration checklist":
            show_checklist()
        else:
            show_question_form()
    show_notice_archive()
    show_evaluation()
    st.html('<footer class="site-footer"><span>Atrisi · Campus notices</span><a href="#top">Back to top ↑</a></footer>')


if __name__ == "__main__":
    main()
