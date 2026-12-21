import pandas as pd
import streamlit as st

st.set_page_config(page_title="IntentGuard", layout="wide")
st.markdown("""
<style>
.block-container{max-width:1210px;padding-top:3.5rem}
[data-testid="stVerticalBlockBorderWrapper"],[data-testid="stVerticalBlock"][data-border="true"]{background:white}
h1,h2,h3{letter-spacing:-.035em}
[data-testid="stMetricValue"]{font-weight:650;color:#39359c}
.eyebrow{font-size:.76rem;font-weight:700;letter-spacing:.12em;color:#4844bd}
.panel{padding:1rem;background:white;border:1px solid #dddfe8;border-radius:12px;text-align:center}
</style>""", unsafe_allow_html=True)
st.title("IntentGuard")
st.write("Intelligent Banking Request Routing")
page = st.segmented_control("Workspace", ["Live Classification", "Model Performance", "How It Works"],
                            default="Live Classification", selection_mode="single", label_visibility="collapsed")
st.divider()


@st.cache_resource
def backend():
    from intent_router import route_message
    from intent_classifier import predict_intent
    return route_message, predict_intent


def set_message(value):
    st.session_state.message = value


def live():
    route, predict = backend()
    left, right = st.columns([5, 6], gap="large")
    with left:
        st.subheader("Customer request")
        message = st.text_area("Customer message", key="message", height=155, max_chars=2000,
                               placeholder="Describe a banking issue…", label_visibility="collapsed")
        run, clear = st.columns([2, 1])
        analyse = run.button("Analyse Request", type="primary", width="stretch")
        clear.button("Clear", on_click=set_message, args=("",), width="stretch")
        st.caption("Try a sample")
        for sample in ["Why was I charged twice?", "Someone stole my card",
                       "I forgot my password and need a home loan", "Tell me a joke", "Help me"]:
            st.button(sample, on_click=set_message, args=(sample,), width="stretch")
    with right, st.container(border=True):
        st.markdown('<div class="eyebrow">ROUTING DECISION</div>', unsafe_allow_html=True)
        if not analyse:
            st.subheader("Ready to analyse")
            st.write("Enter a message or choose a sample, then select Analyse Request.")
            return
        if not message.strip() or not message.isprintable() and any(
            not c.isprintable() and not c.isspace() for c in message
        ):
            st.warning("Enter a readable message before analysing.")
            return
        with st.spinner("Checking scope and department…"):
            result = route(message)
            scores = predict(message)["all_scores"]
        decision = result["decision"]
        titles = {"auto_route_candidate": "Automatic routing candidate", "fraud_review": "Fraud specialist review",
                  "needs_review": "Human review", "unsupported": "Outside supported services",
                  "needs_clarification": "Ask for clarification", "multi_intent_review": "Multiple requests · human review"}
        st.subheader(titles[decision])
        st.write(result["reason"])
        if decision == "auto_route_candidate":
            st.write("**Recommended department** · " + result["intent"].replace("_", " ").title())
        if result["security_alert"]:
            st.error("Security alert · Specialist review required")
        else:
            st.caption("Security alert inactive")
        a, b = st.columns(2)
        a.metric("Supported probability", f"{result['supported_probability']:.2%}")
        b.metric("Intent confidence", f"{result['intent_confidence']:.2%}")
        st.caption("Model scores across four departments. The model always picks one, even outside scope.")
        for label, score in scores.items():
            st.progress(score, text=f"{label.replace('_', ' ').title()} · {score:.2%}")
        st.write("**Detected groups** · " + (", ".join(result["detected_groups"]) or "None"))
        with st.expander("Technical details"):
            st.json({k: v for k, v in result.items() if k != "message"})


@st.cache_data(ttl=600, show_spinner="Evaluating the saved models on the test set…")
def report():
    from evaluation.performance import measure
    return measure()


def performance():
    st.subheader("Model performance")
    st.caption("BANKING77 · Test split · Calculated locally and cached for 10 minutes. Restart after changing models.")
    metrics, counts, table, matrices = report()
    for col, (name, value) in zip(st.columns(4), metrics.items()):
        col.metric(name, f"{value:.2%}" if pd.notna(value) else "Unavailable")
    st.write("**Routing decisions**")
    st.bar_chart(counts, horizontal=True, color="#4844BD", height=230)
    st.write("**Classifier comparison**")
    st.dataframe(table, hide_index=True, width="stretch")
    st.caption("Weighted precision, recall and F1. Scope counts abstentions as errors. Department scores use supported examples only. The v2 Logistic Regression department baseline has no saved report.")
    for name, matrix in matrices.items():
        st.write(name + " · actual rows / predicted columns")
        peak = max(matrix.max().max(), 1)
        def shade(value):
            level = (value / peak) ** 0.5
            ink = "white" if level > .66 else "#17223a"
            return f"background-color:rgba(65,55,180,{level});color:{ink}"
        st.table(matrix.style.map(shade))
    st.warning("Known regression · “My debit card is not working” was flagged as fraud. Fraud conflict thresholds had only one positive validation case. Auto-route precision covers automatic candidates only.")


def guide():
    st.subheader("How it works")
    st.markdown('<div class="panel">Customer message</div>', unsafe_allow_html=True)
    for col, label in zip(st.columns(3), ["Rules & request groups", "Scope · Logistic Regression", "Department · PyTorch"]):
        col.markdown(f'<div class="panel">↓<br><b>{label}</b><br>↓</div>', unsafe_allow_html=True)
    st.markdown('<div class="panel"><b>Routing policy</b><br>↓<br>Final decision</div>', unsafe_allow_html=True)
    st.write("Three independent checks read the same text in sequence. The router combines their outputs.")
    st.subheader("From 77 categories to four departments")
    st.write("Sentence embeddings and cosine similarity helped review BANKING77 categories. The mapping assigns 23 to account access, billing, card issues or fraud. The other 54 are unsupported. At inference both models use their own TF-IDF word and word-pair features.")
    st.subheader("When a person reviews a request")
    st.write("Vague requests prompt clarification. Multiple requests go to a person. Explicit security alerts take priority over scope rejection. Scope scores ≤30% normally mean unsupported, ≥70% supported, and intermediate scores call for review.")
    st.write("An unsupported fraud prediction with ≥95% confidence and ≥15% scope probability goes to a specialist. Other in-scope or uncertain fraud predictions also receive specialist review. Remaining uncertain requests and intent scores below 90% require review. Only the rest qualify for automatic routing.")


try:
    if page == "How It Works":
        guide()
    elif page == "Model Performance":
        performance()
    else:
        live()
except (OSError, ImportError, ValueError, RuntimeError, KeyError, EOFError) as error:
    st.error(f"Section unavailable. Check saved models, data and dependencies. {error}")
st.divider()
st.caption("Educational prototype · Use fictional examples. Decisions are simulated and no request is sent to a bank.")
