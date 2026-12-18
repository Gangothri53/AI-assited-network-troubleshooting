import streamlit as st
import pandas as pd
from streamlit_option_menu import option_menu
import re

from backend.diagnosis_pipeline import diagnose_case


# =========================================================
# PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="NetSageAI",
    page_icon="🌐",
    layout="wide"
)


# =========================================================
# LOAD CSS
# =========================================================

try:
    with open("styles/style.css", "r", encoding="utf-8") as f:
        st.markdown(
            f"<style>{f.read()}</style>",
            unsafe_allow_html=True
        )
except FileNotFoundError:
    st.warning("styles/style.css was not found.")


# =========================================================
# CONSTANTS
# =========================================================

DATASET_PATH = "data/network_cases.csv"
AI_LOG_PATH = "data/ai_log.csv"


# =========================================================
# SESSION STATE
# =========================================================

if "ai_diagnosis" not in st.session_state:
    st.session_state.ai_diagnosis = None

if "current_problem" not in st.session_state:
    st.session_state.current_problem = ""

if "similar_cases" not in st.session_state:
    st.session_state.similar_cases = None

if "reference_evidence" not in st.session_state:
    st.session_state.reference_evidence = ""

if "review_action" not in st.session_state:
    st.session_state.review_action = None

if "review_comment" not in st.session_state:
    st.session_state.review_comment = ""

if "edit_mode" not in st.session_state:
    st.session_state.edit_mode = False


# =========================================================
# PYTHON RULE CHECKER
# =========================================================

def rule_checker(text):
    """
    Python-based safety / evidence checker.

    This does NOT replace Gemini.
    It only detects obvious networking patterns.
    """

    text = str(text).lower()

    findings = []

    # -----------------------------------------------------
    # DHCP / APIPA
    # -----------------------------------------------------

    if re.search(r"169\.254\.\d+\.\d+", text):
        findings.append({
            "issue": "DHCP Failure",
            "evidence": "169.254.x.x APIPA address detected",
            "next_command": "ipconfig /renew"
        })

    # -----------------------------------------------------
    # DNS
    # -----------------------------------------------------

    if (
        "dns" in text
        or "nslookup" in text
        or "dns request timed out" in text
    ):
        findings.append({
            "issue": "Possible DNS Failure",
            "evidence": "DNS-related information detected",
            "next_command": "nslookup google.com"
        })

    # -----------------------------------------------------
    # DEFAULT GATEWAY
    # -----------------------------------------------------

    if (
        "default gateway" in text
        and (
            "missing" in text
            or "none" in text
            or " -" in text
        )
    ):
        findings.append({
            "issue": "Missing Default Gateway",
            "evidence": "Default gateway appears to be missing",
            "next_command": "ipconfig"
        })

    # -----------------------------------------------------
    # PACKET LOSS
    # -----------------------------------------------------

    if re.search(r"\d+%\s*loss", text):
        findings.append({
            "issue": "Packet Loss",
            "evidence": "Packet loss detected",
            "next_command": "ping 8.8.8.8"
        })

    # -----------------------------------------------------
    # OSPF
    # -----------------------------------------------------

    if (
        "ospf" in text
        and (
            "neighbor" in text
            or "adjacency" in text
        )
    ):
        findings.append({
            "issue": "Possible OSPF Neighbor Problem",
            "evidence": "OSPF neighbor/adjacency information detected",
            "next_command": "show ip ospf interface"
        })

    # -----------------------------------------------------
    # VLAN
    # -----------------------------------------------------

    if (
        "vlan" in text
        and (
            "cannot communicate" in text
            or "ping fails" in text
            or "not working" in text
        )
    ):
        findings.append({
            "issue": "Possible VLAN Connectivity Problem",
            "evidence": "VLAN connectivity issue detected",
            "next_command": "show vlan brief"
        })

    return findings


# =========================================================
# SEMANTIC SEARCH
# =========================================================

def find_similar_cases(problem, df, top_k=3):
    """
    Find the most relevant cases from the network dataset.

    Only Problem + Symptoms + Command_Output are used
    as reference evidence.

    Root_Cause and Fix are NOT passed to Gemini.
    """

    from sentence_transformers import SentenceTransformer
    from sklearn.metrics.pairwise import cosine_similarity

    working_df = df.copy()

    working_df["search_text"] = (
        working_df["Problem"].fillna("").astype(str)
        + " "
        + working_df["Symptoms"].fillna("").astype(str)
        + " "
        + working_df["Command_Output"].fillna("").astype(str)
    )

    model = SentenceTransformer(
        "sentence-transformers/all-MiniLM-L6-v2"
    )

    query_embedding = model.encode(
        [problem],
        normalize_embeddings=True
    )

    case_embeddings = model.encode(
        working_df["search_text"].tolist(),
        normalize_embeddings=True
    )

    similarities = cosine_similarity(
        query_embedding,
        case_embeddings
    )[0]

    working_df["similarity"] = similarities

    results = (
        working_df
        .sort_values(
            "similarity",
            ascending=False
        )
        .head(top_k)
        .copy()
    )

    return results


# =========================================================
# BUILD GEMINI REFERENCE EVIDENCE
# =========================================================

def build_reference_evidence(similar_cases):

    evidence = []

    for _, row in similar_cases.iterrows():

        evidence.append(
            f"""
REFERENCE CASE

Problem:
{row.get("Problem", "")}

Symptoms:
{row.get("Symptoms", "")}

Command Output:
{row.get("Command_Output", "")}
"""
        )

    return "\n".join(evidence)


# =========================================================
# SAVE AI LOG
# =========================================================

def save_ai_log(
    problem,
    ai_result,
    reviewer_action,
    reviewer_comment,
    final_result=None
):
    """
    Save AI diagnosis and human review to ai_log.csv.

    Behavior:

    Accepted:
        Final_Root_Cause = AI root cause
        Final_Fix = AI fix

    Edited:
        Final_Root_Cause = edited root cause
        Final_Fix = edited fix

    Rejected:
        Final_Root_Cause = Rejected
        Final_Fix = Rejected
    """

    try:

        # -------------------------------------------------
        # LOAD EXISTING LOG
        # -------------------------------------------------

        try:
            logs = pd.read_csv(AI_LOG_PATH)

        except FileNotFoundError:
            logs = pd.DataFrame()

        # -------------------------------------------------
        # EXTRACT AI RESULT
        # -------------------------------------------------

        if isinstance(ai_result, dict):

            root_cause = ai_result.get(
                "root_cause",
                ""
            )

            confidence = ai_result.get(
                "confidence",
                ""
            )

            evidence = ai_result.get(
                "evidence",
                ""
            )

            fix = ai_result.get(
                "fix",
                ""
            )

            osi_layer = ai_result.get(
                "osi_layer",
                ""
            )

            next_command = ai_result.get(
                "next_command",
                ""
            )

        else:

            root_cause = str(ai_result)
            confidence = ""
            evidence = ""
            fix = ""
            osi_layer = ""
            next_command = ""

        # -------------------------------------------------
        # DETERMINE FINAL RESULT
        # -------------------------------------------------

        if reviewer_action == "Rejected":

            final_root_cause = "Requires Re-diagnosis"
            final_fix = "Requires Re-diagnosis"

        elif reviewer_action == "Edited":

            if isinstance(final_result, dict):

                final_root_cause = final_result.get(
                    "root_cause",
                    root_cause
                )

                final_fix = final_result.get(
                    "fix",
                    fix
                )

            else:

                final_root_cause = root_cause
                final_fix = fix

        else:
            # Accepted

            final_root_cause = root_cause
            final_fix = fix

        # -------------------------------------------------
        # CREATE NEW RECORD
        # -------------------------------------------------

        new_record = pd.DataFrame([{
            "Problem": problem,

            "AI_Root_Cause": root_cause,

            "AI_Confidence": confidence,

            "AI_Evidence": evidence,

            "AI_Fix": fix,

            "AI_OSI_Layer": osi_layer,

            "AI_Next_Command": next_command,

            "Reviewer_Action": reviewer_action,

            "Reviewer_Comment": reviewer_comment,

            "Final_Root_Cause": final_root_cause,

            "Final_Fix": final_fix
        }])

        # -------------------------------------------------
        # APPEND LOG
        # -------------------------------------------------

        logs = pd.concat(
            [logs, new_record],
            ignore_index=True
        )

        # -------------------------------------------------
        # SAVE CSV
        # -------------------------------------------------

        logs.to_csv(
            AI_LOG_PATH,
            index=False
        )

        return True

    except Exception as e:

        st.error(
            f"Unable to save AI log: {e}"
        )

        return False


# =========================================================
# SIDEBAR
# =========================================================

with st.sidebar:

    st.markdown("## 🌐 NetSageAI")

    st.caption(
        "AI-Assisted Network Troubleshooting"
    )

    st.divider()

    selected = option_menu(
        menu_title="Navigation",
        options=[
            "Dashboard",
            "Diagnose",
            "Case History",
            "AI Logs",
            "Analytics"
        ],
        icons=[
            "speedometer2",
            "search",
            "folder",
            "robot",
            "bar-chart"
        ],
        default_index=1
    )

    st.divider()

    st.caption("● SYSTEM ONLINE")


# =========================================================
# DASHBOARD
# =========================================================

if selected == "Dashboard":

    st.title("🌐 NetSageAI")

    st.subheader(
        "AI-Assisted Network Troubleshooting"
    )

    st.write(
        """
        NetSageAI helps troubleshoot network problems
        using semantic retrieval, AI-based diagnosis,
        and human review.
        """
    )

    st.divider()

    # -----------------------------------------------------
    # REFERENCE CASE COUNT
    # -----------------------------------------------------

    try:

        df = pd.read_csv(DATASET_PATH)

        total_cases = len(df)

    except Exception:

        total_cases = 0

    # -----------------------------------------------------
    # AI LOG COUNT
    # -----------------------------------------------------

    try:

        logs = pd.read_csv(AI_LOG_PATH)

        total_logs = len(logs)

    except Exception:

        total_logs = 0

    # -----------------------------------------------------
    # METRICS
    # -----------------------------------------------------

    col1, col2, col3 = st.columns(3)

    with col1:

        st.metric(
            "Reference Cases",
            total_cases
        )

    with col2:

        st.metric(
            "AI Diagnoses",
            total_logs
        )

    with col3:

        st.metric(
            "System Status",
            "ONLINE"
        )

    st.divider()

    st.markdown(
        "### How NetSageAI Works"
    )

    st.write(
        """
        **1. User enters a network problem**

        **2. Python searches the reference dataset**

        **3. Relevant symptoms and command outputs are
        retrieved internally**

        **4. Gemini generates an independent diagnosis**

        **5. Human reviewer accepts, edits, or rejects
        the diagnosis**

        **6. The review is recorded in AI Logs**
        """
    )


# =========================================================
# DIAGNOSE
# =========================================================

elif selected == "Diagnose":

    st.title(
        "AI-Assisted Network Troubleshooting"
    )

    st.write(
        "Describe the network problem. "
        "NetSageAI will automatically find relevant "
        "diagnostic evidence."
    )

    st.divider()

    # -----------------------------------------------------
    # USER INPUT
    # -----------------------------------------------------

    st.markdown("### Problem")

    problem = st.text_area(
        "Problem",
        placeholder=(
            "Example: PC cannot access the internet"
        ),
        height=120,
        label_visibility="collapsed",
        key="diagnose_problem"
    )

    st.write("")

    # -----------------------------------------------------
    # ANALYZE BUTTON
    # -----------------------------------------------------

    if st.button(
        "🔍 ANALYZE NETWORK",
        use_container_width=True,
        key="diagnose_analyze_button"
    ):

        if not problem.strip():

            st.warning(
                "Please describe the network problem."
            )

        else:

            try:

                # =========================================
                # LOAD DATASET
                # =========================================

                df = pd.read_csv(
                    DATASET_PATH
                )

                if df.empty:

                    st.error(
                        "The network dataset is empty."
                    )

                    st.stop()

                # =========================================
                # SEMANTIC SEARCH
                # =========================================

                with st.spinner(
                    "Searching relevant network cases..."
                ):

                    similar_cases = find_similar_cases(
                        problem,
                        df,
                        top_k=3
                    )

                st.session_state.current_problem = problem

                st.session_state.similar_cases = (
                    similar_cases
                )

                # =========================================
                # BUILD REFERENCE EVIDENCE
                # =========================================

                reference_text = (
                    build_reference_evidence(
                        similar_cases
                    )
                )

                st.session_state.reference_evidence = (
                    reference_text
                )

                # =========================================
                # GEMINI DIAGNOSIS
                # =========================================

                with st.spinner(
                    "Gemini is analyzing the network problem..."
                ):

                    ai_result = diagnose_case(
                        problem,
                        reference_text
                    )

                st.session_state.ai_diagnosis = (
                    ai_result
                )

                st.session_state.review_action = None
                st.session_state.review_comment = ""
                st.session_state.edit_mode = False

                # =========================================
                # SUCCESS
                # =========================================

                st.success(
                    "AI diagnosis generated successfully."
                )

            except Exception as e:

                st.error(
                    f"Diagnosis failed: {e}"
                )

    # =====================================================
    # AI DIAGNOSIS RESULT
    # =====================================================

    if st.session_state.ai_diagnosis is not None:

        result = st.session_state.ai_diagnosis

        st.divider()

        st.markdown(
            "## 🤖 AI DIAGNOSIS"
        )

        # -------------------------------------------------
        # DICTIONARY RESPONSE
        # -------------------------------------------------

        if isinstance(result, dict):

            root_cause = result.get(
                "root_cause",
                "Not provided"
            )

            confidence = result.get(
                "confidence",
                "Not provided"
            )

            evidence = result.get(
                "evidence",
                "Not provided"
            )

            fix = result.get(
                "fix",
                "Not provided"
            )

            osi_layer = result.get(
                "osi_layer",
                "Not provided"
            )

            next_command = result.get(
                "next_command",
                "Not Required"
            )

            # -------------------------------------------------
            # ROOT CAUSE
            # -------------------------------------------------

            st.markdown(
                "### Root Cause"
            )

            st.write(root_cause)

            # -------------------------------------------------
            # CONFIDENCE
            # -------------------------------------------------

            st.markdown(
                "### Confidence"
            )

            st.write(
                f"{confidence}%"
                if str(confidence).isdigit()
                else confidence
            )

            # -------------------------------------------------
            # EVIDENCE
            # -------------------------------------------------

            st.markdown(
                "### Evidence"
            )

            st.write(evidence)

            # -------------------------------------------------
            # FIX
            # -------------------------------------------------

            st.markdown(
                "### Recommended Fix"
            )

            st.write(fix)

            # -------------------------------------------------
            # OSI LAYER
            # -------------------------------------------------

            st.markdown(
                "### OSI Layer"
            )

            st.write(osi_layer)

            # -------------------------------------------------
            # NEXT COMMAND
            # -------------------------------------------------

            if (
                next_command
                and str(next_command).lower()
                not in [
                    "not required",
                    "none",
                    "n/a",
                    ""
                ]
            ):
#“Only show the next command if Gemini provided a non-empty and meaningful command.”
                st.markdown(
                    "### Recommended Next Command"
                )

                st.code(
                    str(next_command)
                )

        else:

            st.write(result)

        # =================================================
        # HUMAN REVIEW
        # =================================================

        st.divider()

        st.markdown(
            "## 👤 HUMAN REVIEW"
        )

        st.write(
            "Review the AI-generated diagnosis before "
            "accepting it."
        )

        review_comment = st.text_area(
            "Reviewer Comment",
            placeholder=(
                "Explain why you accepted, edited, "
                "or rejected the diagnosis..."
            ),
            key="review_comment_box"
        )

        col1, col2, col3 = st.columns(3)

        # =================================================
        # ACCEPT
        # =================================================

        with col1:

            if st.button(
                "✓ Accept",
                use_container_width=True,
                key="accept_diagnosis"
            ):

                st.session_state.review_action = (
                    "Accepted"
                )

                success = save_ai_log(
                    problem=st.session_state.current_problem,
                    ai_result=result,
                    reviewer_action="Accepted",
                    reviewer_comment=review_comment
                )

                if success:

                    st.success(
                        "AI diagnosis accepted and logged."
                    )

        # =================================================
        # EDIT
        # =================================================

        with col2:

            if st.button(
                "✎ Edit",
                use_container_width=True,
                key="edit_diagnosis"
            ):

                st.session_state.review_action = (
                    "Edited"
                )

                st.session_state.edit_mode = True

                st.rerun()

        # =================================================
        # REJECT
        # =================================================

        with col3:

            if st.button(
                "✕ Reject",
                use_container_width=True,
                key="reject_diagnosis"
            ):

                st.session_state.review_action = (
                    "Rejected"
                )

                success = save_ai_log(
                    problem=st.session_state.current_problem,
                    ai_result=result,
                    reviewer_action="Rejected",
                    reviewer_comment=review_comment
                )

                if success:

                    st.error(
                        "AI diagnosis rejected and logged."
                    )

        # =================================================
        # EDIT MODE
        # =================================================

        if st.session_state.get(
            "edit_mode",
            False
        ):

            st.divider()

            st.markdown(
                "### ✎ Edit AI Diagnosis"
            )

            if isinstance(result, dict):

                edited_root_cause = st.text_input(
                    "Root Cause",
                    value=str(
                        result.get(
                            "root_cause",
                            ""
                        )
                    ),
                    key="edited_root_cause"
                )

                edited_fix = st.text_area(
                    "Recommended Fix",
                    value=str(
                        result.get(
                            "fix",
                            ""
                        )
                    ),
                    key="edited_fix"
                )

                edited_evidence = st.text_area(
                    "Evidence",
                    value=str(
                        result.get(
                            "evidence",
                            ""
                        )
                    ),
                    key="edited_evidence"
                )

                if st.button(
                    "💾 Save Edited Diagnosis",
                    use_container_width=True,
                    key="save_edited_diagnosis"
                ):

                    edited_result = result.copy()

                    edited_result[
                        "root_cause"
                    ] = edited_root_cause

                    edited_result[
                        "fix"
                    ] = edited_fix

                    edited_result[
                        "evidence"
                    ] = edited_evidence

                    st.session_state.ai_diagnosis = (
                        edited_result
                    )

                    success = save_ai_log(
                        problem=st.session_state.current_problem,
                        ai_result=result,
                        reviewer_action="Edited",
                        reviewer_comment=review_comment,
                        final_result=edited_result
                    )

                    if success:

                        st.session_state.edit_mode = False

                        st.success(
                            "Edited diagnosis saved and logged."
                        )

                        st.rerun()


# =========================================================
# CASE HISTORY
# =========================================================

elif selected == "Case History":

    st.title("📁 Case History")

    st.write(
        "Browse the network troubleshooting cases "
        "available in the reference dataset."
    )

    st.divider()

    try:

        df = pd.read_csv(
            DATASET_PATH
        )

    except FileNotFoundError:

        st.error(
            "data/network_cases.csv was not found."
        )

        st.stop()

    except Exception as e:

        st.error(
            f"Unable to load dataset: {e}"
        )

        st.stop()

    st.success(
        f"Loaded {len(df)} reference cases."
    )

    # -----------------------------------------------------
    # SEARCH
    # -----------------------------------------------------

    search = st.text_input(
        "🔎 Search Cases",
        placeholder=(
            "Search by Case ID, Category, Problem, "
            "Symptoms, Severity..."
        ),
        key="case_history_search"
    )

    # -----------------------------------------------------
    # FILTERS
    # -----------------------------------------------------

    col1, col2 = st.columns(2)

    with col1:

        if "Category" in df.columns:

            categories = [
                "All"
            ] + sorted(
                df["Category"]
                .dropna()
                .astype(str)
                .unique()
                .tolist()
            )

            selected_category = st.selectbox(
                "Category",
                categories,
                key="case_history_category"
            )

        else:

            selected_category = "All"

    with col2:

        if "Severity" in df.columns:

            severities = [
                "All"
            ] + sorted(
                df["Severity"]
                .dropna()
                .astype(str)
                .unique()
                .tolist()
            )

            selected_severity = st.selectbox(
                "Severity",
                severities,
                key="case_history_severity"
            )

        else:

            selected_severity = "All"

    # -----------------------------------------------------
    # APPLY FILTERS
    # -----------------------------------------------------

    filtered_df = df.copy()

    if search:

        search_lower = search.lower()

        search_mask = (
            filtered_df
            .astype(str)
            .apply(
                lambda column:
                column.str.lower().str.contains(
                    search_lower,
                    na=False
                )
            )
            .any(axis=1)
        )

        filtered_df = filtered_df[
            search_mask
        ]

    if (
        selected_category != "All"
        and "Category" in filtered_df.columns
    ):

        filtered_df = filtered_df[
            filtered_df["Category"].astype(str)
            == selected_category
        ]

    if (
        selected_severity != "All"
        and "Severity" in filtered_df.columns
    ):

        filtered_df = filtered_df[
            filtered_df["Severity"].astype(str)
            == selected_severity
        ]

    st.write(
        f"Showing **{len(filtered_df)}** "
        f"of **{len(df)}** cases"
    )

    # -----------------------------------------------------
    # TABLE
    # -----------------------------------------------------

    history_columns = [
        "Case_ID",
        "Category",
        "Problem",
        "Symptoms",
        "Severity",
        "OSI_Layer"
    ]

    available_columns = [
        column
        for column in history_columns
        if column in filtered_df.columns
    ]

    st.dataframe(
        filtered_df[available_columns],
        use_container_width=True,
        hide_index=True
    )

    # -----------------------------------------------------
    # CASE DETAILS
    # -----------------------------------------------------

    st.divider()

    st.markdown(
        "### 📄 View Case Details"
    )

    if (
        "Case_ID" in filtered_df.columns
        and not filtered_df.empty
    ):

        case_ids = (
            filtered_df["Case_ID"]
            .astype(str)
            .tolist()
        )

        selected_case_id = st.selectbox(
            "Select Case",
            case_ids,
            key="selected_case_history_case"
        )

        selected_case = filtered_df[
            filtered_df["Case_ID"].astype(str)
            == selected_case_id
        ].iloc[0]

        st.markdown(
            f"## Case {selected_case_id}"
        )

        col1, col2 = st.columns(2)

        with col1:

            st.markdown("**Category**")

            st.write(
                selected_case.get(
                    "Category",
                    ""
                )
            )

            st.markdown("**Problem**")

            st.write(
                selected_case.get(
                    "Problem",
                    ""
                )
            )

            st.markdown("**Symptoms**")

            st.write(
                selected_case.get(
                    "Symptoms",
                    ""
                )
            )

        with col2:

            st.markdown("**Severity**")

            st.write(
                selected_case.get(
                    "Severity",
                    ""
                )
            )

            st.markdown("**OSI Layer**")

            st.write(
                selected_case.get(
                    "OSI_Layer",
                    ""
                )
            )

        st.markdown(
            "**Command Output**"
        )

        st.code(
            str(
                selected_case.get(
                    "Command_Output",
                    ""
                )
            )
        )

    else:

        st.info(
            "No cases match the selected filters."
        )


# =========================================================
# AI LOGS
# =========================================================

elif selected == "AI Logs":

    st.title("🤖 AI Logs")

    st.write(
        "AI diagnosis and human review records."
    )

    st.divider()

    try:

        ai_logs = pd.read_csv(
            AI_LOG_PATH
        )

        if ai_logs.empty:

            st.info(
                "No AI logs have been created yet."
            )

        else:

            st.success(
                f"Loaded {len(ai_logs)} AI log records."
            )

            st.dataframe(
                ai_logs,
                use_container_width=True,
                hide_index=True
            )

    except FileNotFoundError:

        st.info(
            "No AI logs have been created yet."
        )

        st.write(
            "AI logs will appear here after a case "
            "is analyzed and reviewed."
        )


# =========================================================
# ANALYTICS
# =========================================================

elif selected == "Analytics":

    st.title("📈 Analytics")

    st.write(
        "Network troubleshooting and AI review analytics."
    )

    st.divider()

    # -----------------------------------------------------
    # REFERENCE DATASET
    # -----------------------------------------------------

    try:

        df = pd.read_csv(
            DATASET_PATH
        )

    except Exception:

        st.error(
            "Unable to load network_cases.csv."
        )

        st.stop()

    # -----------------------------------------------------
    # DATASET METRICS
    # -----------------------------------------------------

    total_cases = len(df)

    category_count = (
        df["Category"].nunique()
        if "Category" in df.columns
        else 0
    )

    severity_count = (
        df["Severity"].nunique()
        if "Severity" in df.columns
        else 0
    )

    col1, col2, col3 = st.columns(3)

    with col1:

        st.metric(
            "Total Reference Cases",
            total_cases
        )

    with col2:

        st.metric(
            "Categories",
            category_count
        )

    with col3:

        st.metric(
            "Severity Levels",
            severity_count
        )

    # -----------------------------------------------------
    # CATEGORY GRAPH
    # -----------------------------------------------------

    st.divider()

    if "Category" in df.columns:

        st.subheader(
            "Network Cases by Category"
        )

        category_counts = (
            df["Category"]
            .value_counts()
        )

        st.bar_chart(
            category_counts
        )

    # -----------------------------------------------------
    # SEVERITY GRAPH
    # -----------------------------------------------------

    if "Severity" in df.columns:

        st.subheader(
            "Network Cases by Severity"
        )

        severity_counts = (
            df["Severity"]
            .value_counts()
        )

        st.bar_chart(
            severity_counts
        )

    # -----------------------------------------------------
    # OSI GRAPH
    # -----------------------------------------------------

    if "OSI_Layer" in df.columns:

        st.subheader(
            "Network Cases by OSI Layer"
        )

        osi_counts = (
            df["OSI_Layer"]
            .value_counts()
        )

        st.bar_chart(
            osi_counts
        )

    # -----------------------------------------------------
    # AI REVIEW ANALYTICS
    # -----------------------------------------------------

    st.divider()

    st.subheader(
        "AI Review Statistics"
    )

    try:

        ai_logs = pd.read_csv(
            AI_LOG_PATH
        )

        if (
            "Reviewer_Action"
            in ai_logs.columns
        ):

            actions = (
                ai_logs["Reviewer_Action"]
                .astype(str)
                .str.lower()
                .str.strip()
            )

            accepted = (
                actions.eq("accepted").sum()
            )

            edited = (
                actions.eq("edited").sum()
            )

            rejected = (
                actions.eq("rejected").sum()
            )

        else:

            accepted = 0
            edited = 0
            rejected = 0

        col1, col2, col3 = st.columns(3)

        with col1:

            st.metric(
                "Accepted",
                accepted
            )

        with col2:

            st.metric(
                "Edited",
                edited
            )

        with col3:

            st.metric(
                "Rejected",
                rejected
            )

    except FileNotFoundError:

        st.info(
            "AI review analytics will appear after "
            "the first diagnosis is reviewed."
        )