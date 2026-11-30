import streamlit as st
import pandas as pd
import graphviz
import uuid
import plotly.graph_objects as go
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, AIMessage

# Import AI Agent & Database functions
from agent_cdb import analyze_documents, get_agent_system_prompt, get_llm, generate_final_report, evaluate_turn, run_decision_tree
import database as db

load_dotenv()

st.set_page_config(page_title="Dynamic AI Interviewer", page_icon="🧠", layout="wide")

# ==========================================
# 1. SESSION STATE INITIALIZATION
# ==========================================
if "session_id" not in st.session_state:
    st.session_state.session_id = str(uuid.uuid4())
if "turn_count" not in st.session_state:
    st.session_state.turn_count = 0
if "is_complete" not in st.session_state:
    st.session_state.is_complete = False

MAX_QUESTIONS = 5

context, chat_history, turn_evaluations = db.load_session(st.session_state.session_id)

# ==========================================
# 2. SIDEBAR
# ==========================================
with st.sidebar:
    st.title("⚙️ Interview Setup")
    st.caption(f"Session ID: {st.session_state.session_id[:8]}...")
    
    jd_file = st.file_uploader("1. Upload Job Description *", type="pdf")
    resume_file = st.file_uploader("2. Upload Resume (Opt)", type="pdf")
    
    if st.button("Start Interview", type="primary", use_container_width=True):
        if not jd_file:
            st.error("Job Description is required!")
        else:
            with st.spinner("Analyzing JD & Resume..."):
                st.session_state.session_id = str(uuid.uuid4())
                st.session_state.turn_count = 0
                st.session_state.is_complete = False
                
                context = analyze_documents(jd_file, resume_file)
                system_msg = get_agent_system_prompt(context)
                trigger_msg = HumanMessage(content="I'm ready. Introduce yourself and ask the first question.")
                
                chat_history = [system_msg, trigger_msg]
                turn_evaluations = []
                
                llm = get_llm()
                first_turn = llm.invoke(chat_history)
                chat_history.append(AIMessage(content=first_turn.content))
                
                db.save_session(st.session_state.session_id, context, chat_history, turn_evaluations)
                st.rerun()

    if context:
        st.divider()
        st.caption("🎯 **Focus Areas**")
        for area in context.interview_focus_areas:
            st.markdown(f"- {area}")

# ==========================================
# 3. MAIN CHAT
# ==========================================
st.title("🤖 Dynamic AI Interviewer")

if not context:
    st.info("👈 Upload a Job Description to begin.")
    st.stop()

progress = st.session_state.turn_count / MAX_QUESTIONS
st.progress(progress, text=f"Question {st.session_state.turn_count} of {MAX_QUESTIONS}")

for msg in chat_history[2:]:
    role = "assistant" if isinstance(msg, AIMessage) else "user"
    with st.chat_message(role):
        st.markdown(msg.content)

# ==========================================
# 4. CHAT LOOP & EVALUATION
# ==========================================
if not st.session_state.is_complete:
    user_answer = st.chat_input("Type your answer here...")
    
    if user_answer:
        with st.chat_message("user"):
            st.markdown(user_answer)
        
        chat_history.append(HumanMessage(content=user_answer))
        st.session_state.turn_count += 1

        if st.session_state.turn_count >= MAX_QUESTIONS:
            st.session_state.is_complete = True
            db.save_session(st.session_state.session_id, context, chat_history, turn_evaluations)
            st.rerun()
            
        with st.spinner("Evaluating answer..."):
            turn_data = evaluate_turn(chat_history)
            turn_evaluations.append(turn_data)
            chat_history.append(AIMessage(content=turn_data.ai_spoken_response))
            
            db.save_session(st.session_state.session_id, context, chat_history, turn_evaluations)
            st.rerun()

# ==========================================
# 5. FINAL REPORT (POWERED BY DECISION TREE)
# ==========================================
else:
    st.divider()
    with st.spinner("Compiling Algorithmic Decision Report..."):
        report = generate_final_report(chat_history)
        evals = turn_evaluations
        
        # 1. Aggregate Scores for the Decision Tree
        avg_correct = sum(e.correctness_score for e in evals) / len(evals)
        avg_prob    = sum(e.problem_solving_score for e in evals) / len(evals)
        avg_comm    = sum(e.communication_score for e in evals) / len(evals)
        avg_conf    = sum(e.confidence_score for e in evals) / len(evals)
        
        features = {
            "understanding": avg_correct,
            "reasoning": avg_prob,
            "clarity": avg_comm,
            "confidence": avg_conf,
            "coverage": report.technical_rating # Fallback coverage to LLM's overall rating
        }
        
        # 2. Run the Tree
        tree_results = run_decision_tree(features)
        
        # --- 1. SUMMARY PANEL ---
        st.header("📋 Algorithmic Executive Summary")
        
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Tech Correctness",  f"{avg_correct:.1f}/5.0")
        col2.metric("Problem Solving",   f"{avg_prob:.1f}/5.0")
        col3.metric("Communication",     f"{avg_comm:.1f}/5.0")
        
        # Color coding based on algorithmic decision
        dec_color = "green" if "Hire" in tree_results["decision"] and "No" not in tree_results["decision"] else "red"
        if "Review" in tree_results["decision"] or "Discuss" in tree_results["decision"]:
            dec_color = "orange"
            
        col4.markdown(f"### :{dec_color}[{tree_results['decision']}]")
        st.caption(f"**Reasoning:** {tree_results['reason']}")
        
        st.divider()
        
        # --- 2. RISK FLAGS & NEXT STEPS ---
        st.subheader("🚨 Risk Analysis & Next Steps")
        
        # Catch cheating flags from the LLM turn evals
        cheating_flags = sum(1 for e in evals if e.tone_shift_flag)
        if cheating_flags > 0:
            st.warning(f"**Integrity Warning:** {cheating_flags} instance(s) of sudden vocabulary shifts detected.", icon="🚩")
            
        # Display Decision Tree Flags
        for flag in tree_results["risk_flags"]:
            if "RED FLAG" in flag:
                st.error(f"**{flag}**", icon="🛑")
            else:
                st.warning(f"**{flag}**", icon="⚠️")
                
        if not tree_results["risk_flags"] and cheating_flags == 0:
            st.success("No behavioral or technical risk flags detected.", icon="✅")
            
        st.markdown("**Recommended Next Steps:**")
        for step in tree_results["next_steps"]:
            st.markdown(f"- {step}")

        st.divider()

        # --- 3. 2D KNOWLEDGE MATRIX ---
        st.subheader("🎯 2D Knowledge Depth Matrix")
        st.caption("X-axis: Confidence | Y-axis: Correctness | Size: Depth | Color: Mastery")

        if evals:
            depth_to_size = {"surface": 30, "partial": 55, "deep": 85}
            def score_to_green(composite: float) -> str:
                t = max(0.0, min(1.0, (composite - 1) / 4))
                r = int(183 + t * (26  - 183))
                g = int(228 + t * (110 - 228))
                b = int(176 + t * (46  - 176))
                return f"rgb({r},{g},{b})"

            concepts, x_vals, y_vals, sizes, colors, depths, composites = [], [], [], [], [], [], []

            for e in evals:
                composite = (e.correctness_score + e.problem_solving_score + e.communication_score + e.confidence_score) / 4
                concepts.append(e.concept_tested)
                x_vals.append(e.confidence_score)
                y_vals.append(e.correctness_score)
                sizes.append(depth_to_size.get(e.depth.lower(), 40))
                colors.append(score_to_green(composite))
                depths.append(e.depth.title())
                composites.append(round(composite, 2))

            fig = go.Figure()
            fig.add_trace(go.Scatter(
                x=x_vals, y=y_vals, mode="markers+text", text=concepts,
                textposition="middle center", textfont=dict(size=11, color="white", family="Arial Black"),
                marker=dict(size=sizes, color=colors, line=dict(width=2, color="rgba(255,255,255,0.6)"), opacity=0.92, sizemode="diameter"),
                hovertemplate="<b>%{text}</b><br>Confidence: %{x}/5<br>Correctness: %{y}/5<br>Depth: %{customdata[0]}<br>Composite: %{customdata[1]}/5<extra></extra>",
                customdata=list(zip(depths, composites)),
            ))

            dark_bg, plot_bg = "#1e2130", "#262b3d"
            grid_color, axis_color = "rgba(255,255,255,0.08)", "rgba(255,255,255,0.55)"
            
            fig.update_layout(
                paper_bgcolor=dark_bg, plot_bgcolor=plot_bg,
                xaxis=dict(title=dict(text="Confidence Score", font=dict(color=axis_color)), range=[0, 5.5], dtick=1, tickfont=dict(color=axis_color), gridcolor=grid_color),
                yaxis=dict(title=dict(text="Correctness Score", font=dict(color=axis_color)), range=[0, 5.5], dtick=1, tickfont=dict(color=axis_color), gridcolor=grid_color),
                showlegend=False, height=480, margin=dict(l=20, r=20, t=40, b=20),
            )
            st.plotly_chart(fig, use_container_width=True)

        st.divider()

        # --- 4. KNOWLEDGE GRAPH ---
        st.subheader("🕸️ Concept Topology Graph")
        if evals:
            graph = graphviz.Digraph()
            graph.attr(rankdir='LR', splines='ortho') 
            concept_nodes = {}
            for i, eval_data in enumerate(evals):
                node_id = f"node_{i}"
                concept = eval_data.concept_tested
                score   = eval_data.correctness_score
                icon = "✅" if score >= 4 else ("⚠️" if score == 3 else "❌")
                color = "#d4edda" if score >= 4 else ("#fff3cd" if score == 3 else "#f8d7da")
                font_color = "#155724" if score >= 4 else ("#856404" if score == 3 else "#721c24")
                
                label = f"{concept}\n{score}/5 {icon} | {eval_data.depth.title()} | Conf: {eval_data.confidence_score}"
                graph.node(node_id, label=label, style="filled, rounded", fillcolor=color, fontcolor=font_color, shape="box")
                concept_nodes[concept.lower()] = node_id
                
                if i > 0:
                    graph.edge(f"node_{i-1}", node_id, style="dotted", color="gray", dir="none")
                
                linked = eval_data.linked_concept.lower()
                if linked != "none" and linked in concept_nodes and concept_nodes[linked] != node_id:
                    graph.edge(concept_nodes[linked], node_id, label=" builds on ", color="blue", fontcolor="blue", fontsize="10")
                elif i > 0 and eval_data.depth == "surface":
                    graph.edge(f"node_{i-1}", node_id, label=" probed deeper ", color="orange", fontcolor="orange", fontsize="10")

            st.graphviz_chart(graph)
            
        st.divider()
        col_str, col_gap = st.columns(2)
        with col_str:
            st.markdown("#### 🌟 Core Strengths")
            for s in report.strengths: st.markdown(f"- {s}")
        with col_gap:
            st.markdown("#### ⚠️ Knowledge Gaps")
            for g in report.gaps: st.markdown(f"- {g}")