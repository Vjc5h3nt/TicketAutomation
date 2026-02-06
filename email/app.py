import streamlit as st
import os
import json
import boto3
import requests
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

from config import (
    QUERY_API_BASE_URL, QUERY_API_PATH, AWS_REGION, BEDROCK_MODEL_ID,
    JIRA_URL, JIRA_EMAIL, JIRA_API_TOKEN, JIRA_PROJECT_KEY
)
from services.query_client import query_ticket_solution
from services.email_sender import send_department_email

# Page configuration
st.set_page_config(
    page_title="Ticket Support Assistant",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Styling
st.markdown("""
<style>
    .main {
        background-color: #0e1117;
    }
    .stChatMessage {
        border-radius: 15px;
        padding: 10px;
        margin-bottom: 10px;
    }
    .stButton>button {
        border-radius: 12px;
        font-weight: 600;
        transition: all 0.3s ease;
    }
    /* Status Badges */
    .status-badge {
        padding: 4px 12px;
        border-radius: 8px;
        font-size: 0.85rem;
        font-weight: 700;
        display: inline-block;
        margin-left: 5px;
    }
    .status-running {
        background-color: #0d3821;
        color: #4ade80;
        border: 1px solid #14532d;
    }
    .status-offline {
        background-color: #3f1616;
        color: #f87171;
        border: 1px solid #7f1d1d;
    }
    /* Modern Sidebar Cards */
    [data-testid="stSidebar"] .element-container {
        margin-bottom: 0.5rem;
    }
    .sidebar-card {
        background-color: #1a1c23;
        padding: 15px;
        border-radius: 12px;
        border: 1px solid #2d3139;
        margin-bottom: 15px;
    }
    .sidebar-title {
        color: #94a3b8;
        font-size: 0.8rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        margin-bottom: 10px;
    }
</style>
""", unsafe_allow_html=True)

# Initialize Bedrock client for department classification
bedrock_runtime = boto3.client(
    service_name="bedrock-runtime",
    region_name=AWS_REGION
)

def classify_department(ticket_text, solution_text):
    """Use Bedrock to deduce department (frontend/backend)"""
    prompt = f"""You are a ticket routing assistant.
Based on the following ticket and its solution, decide if this issue should be sent to the 'frontend' or 'backend' team.
Reply with ONLY the word 'frontend' or 'backend'.

Ticket: {ticket_text}
Solution: {solution_text}

Department:"""
    
    body = {
        "anthropic_version": "bedrock-2023-05-31",
        "max_tokens": 10,
        "temperature": 0,
        "messages": [{"role": "user", "content": prompt}]
    }
    
    try:
        response = bedrock_runtime.invoke_model(
            modelId=BEDROCK_MODEL_ID,
            body=json.dumps(body),
            contentType="application/json",
            accept="application/json"
        )
        response_body = json.loads(response["body"].read())
        dept = response_body["content"][0]["text"].strip().lower()
        if "frontend" in dept: return "frontend"
        if "backend" in dept: return "backend"
        return "backend" # Default
    except Exception as e:
        st.error(f"Classification error: {e}")
        return "backend"

# Session State
if "messages" not in st.session_state:
    st.session_state.messages = []
if "last_query" not in st.session_state:
    st.session_state.last_query = None
if "last_response" not in st.session_state:
    st.session_state.last_response = None
if "confirm_pending" not in st.session_state:
    st.session_state.confirm_pending = False

from agent.graph import create_agent_graph
from langchain_core.messages import HumanMessage, ToolMessage
from services.process_manager import (
    start_processor, stop_processor, is_processor_running, get_latest_logs
)
import json

# Initialize Agent
if "agent_graph" not in st.session_state:
    st.session_state.agent_graph = create_agent_graph()

def intelligent_agent(user_input):
    """Run the input through the LangGraph agent."""
    state = {"messages": [HumanMessage(content=user_input)]}
    
    events = list(st.session_state.agent_graph.stream(state, stream_mode="values"))
    final_state = events[-1]
    last_message = final_state["messages"][-1]
    final_response = last_message.content
    
    # Extract chunks from the last tool execution (if any)
    chunks_data = []
    messages = final_state["messages"]
    # Look backwards for a ToolMessage
    for msg in reversed(messages):
        if isinstance(msg, ToolMessage) and msg.name == "query_ticket":
            try:
                data = json.loads(msg.content)
                chunks_data = data.get("chunks", [])
                break
            except:
                pass
                
    return final_response, chunks_data

# Sidebar
with st.sidebar:
    st.title("⚙️ Support Settings")
    
    # SYSTEM STATUS CONTAINER
    with st.container():
        st.markdown('<div class="sidebar-title">System Health</div>', unsafe_allow_html=True)
        
        # API Health Check
        api_status_html = ""
        try:
            health_url = f"{QUERY_API_BASE_URL.rstrip('/')}/health"
            health_resp = requests.get(health_url, timeout=2)
            if health_resp.status_code == 200:
                api_status_html = '<span class="status-badge status-running">● RUNNING</span>'
            else:
                api_status_html = f'<span class="status-badge status-offline">○ OFFLINE ({health_resp.status_code})</span>'
        except:
            api_status_html = '<span class="status-badge status-offline">○ OFFLINE</span>'
            
        st.markdown(f"**Ticket API:** {api_status_html}", unsafe_allow_html=True)
        
        # Email Processor Check
        email_running = is_processor_running("email")
        email_status_html = f'<span class="status-badge {"status-running" if email_running else "status-offline"}">{"●" if email_running else "○"} {"RUNNING" if email_running else "STOPPED"}</span>'
        st.markdown(f"**Email Service:** {email_status_html}", unsafe_allow_html=True)

        # Jira Processor Check
        jira_running = is_processor_running("jira")
        jira_status_html = f'<span class="status-badge {"status-running" if jira_running else "status-offline"}">{"●" if jira_running else "○"} {"RUNNING" if jira_running else "STOPPED"}</span>'
        st.markdown(f"**Jira Service:** {jira_status_html}", unsafe_allow_html=True)

    st.divider()

    # CONTROL CENTER
    with st.container():
        st.markdown('<div class="sidebar-title">Service Controls</div>', unsafe_allow_html=True)
        
        # Action buttons
        if st.button("🗑️ Clear Chat History", use_container_width=True):
            st.session_state.messages = []
            st.session_state.confirm_pending = False
            st.rerun()

        st.write("") # Spacer
        
        c1, c2 = st.columns(2)
        with c1:
            if st.button("📧 Email", use_container_width=True, help="Toggle Email Service", type="primary" if email_running else "secondary"):
                if email_running: stop_processor("email")
                else: start_processor("email")
                st.rerun()
        with c2:
            if st.button("🚀 Jira", use_container_width=True, help="Toggle Jira Service", type="primary" if jira_running else "secondary"):
                if jira_running: stop_processor("jira")
                else: start_processor("jira")
                st.rerun()

    st.divider()

    # LOG TRACKING
    with st.expander("� Live Logs View", expanded=False):
        log_type = st.radio("Log Source:", ["Email", "Jira"], horizontal=True)
        @st.fragment(run_every="5s")
        def show_sidebar_logs():
            logs = get_latest_logs(log_type.lower(), 10)
            st.code(logs, language="text")
        show_sidebar_logs()
            
    st.divider()

    # MODEL INFO CONTAINER
    with st.expander("ℹ️ Model Configuration", expanded=False):
        st.markdown(f"**Model ID:**\n`{BEDROCK_MODEL_ID}`")
        st.markdown(f"**Region:** `{AWS_REGION}`")
        st.markdown(f"**Database:** `7 Shards Parallel Search`")

    st.divider()
    
    # PREFERENCES
    with st.container():
        st.markdown('<div class="sidebar-title">Interface Settings</div>', unsafe_allow_html=True)
        show_chunks = st.toggle("🔍 Show Debug Knowledge", value=False)

# Tabs for Main View
tab1, tab2, tab3 = st.tabs(["💬 Chat", "📬 Email History", "📋 Jira History"])

with tab1:
    # Main UI
    st.title("Ticket Support Assistant")
    st.write("Professional support for technical inquiries.")

    # Render Chat
    for idx, message in enumerate(st.session_state.messages):
        with st.chat_message(message["role"]):
            # Custom rendering for citations in assistant messages
            text = message["content"]
            chunks = message.get("chunks", [])
            
            if message["role"] == "assistant":
                # Show Retrieval Stats if chunks exist
                if chunks:
                    unique_parts = sorted(list(set(c.get("chunk_id", "?") for c in chunks)))
                    st.write(f"🔍 *Knowledge Base: Inspected {len(chunks)} relevant records from parts: {', '.join(map(str, unique_parts))}*")
                    
                    with st.expander("📂 View Full Retrieved Knowledge (Drop-down)"):
                        for i, chunk in enumerate(chunks):
                            meta = chunk.get("metadata", {})
                            ticket_ref = meta.get("subject") or meta.get("inc_short_description") or meta.get("id") or f"Record {i+1}"
                            part_id = chunk.get("chunk_id", "?")
                            st.markdown(f"**[{i+1}] Part {part_id} | {ticket_ref}** (Distance: {chunk.get('distance', 0):.4f})")
                            st.info(chunk.get("document", "No content available."))
                            st.divider()

                # Stylize "Sources:" block if present
                if "Sources:" in text:
                    parts = text.split("Sources:")
                    main_answer = parts[0]
                    sources_text = parts[1].strip()
                    
                    st.markdown(main_answer)
                    
                    # Dropdown for sources (citations)
                    with st.expander("📚 View Cited Sources"):
                        st.markdown(sources_text)
                else:
                    st.markdown(text)
            else:
                st.markdown(text)
            
            # Action Icons (Notify Team) - render only for assistant messages
            if message.get("role") == "assistant" and "Notification sent" not in text and "System:" not in text:
                # Use a more generous column ratio (0.8, 0.2) to prevent squashing the animation
                col_spacer, col_btn = st.columns([0.75, 0.25])
                with col_btn:
                    if st.button("🔔 Notify Team", key=f"notify_{idx}", help="Email relevant department", use_container_width=True, type="secondary"):
                        # Get the user query (previous message)
                        user_query = "Unknown Issue"
                        if idx > 0 and st.session_state.messages[idx-1]["role"] == "user":
                            user_query = st.session_state.messages[idx-1]["content"]
                        
                        # Use st.status for a much more "beautiful" and modern animation than st.spinner
                        with st.status("🚀 Escalating to department...", expanded=False) as status:
                            # 1. Identify department
                            st.write("🔍 Identifying relevant department...")
                            dept = classify_department(user_query, message["content"])
                            
                            # 2. Build email content
                            st.write(f"📧 Preparing escalation email for {dept.capitalize()} Team...")
                            subj = f"Support Escalation: {user_query[:50]}..."
                            body = (
                                f"An issue has been escalated from the AI Chat Interface.\n\n"
                                f"User: Support User\n"
                                f"Problem: {user_query}\n\n"
                                f"AI Proposed Solution:\n{message['content']}\n\n"
                                f"Action Required: Please review and assist the user."
                            )
                            
                            # 3. Send via service
                            result = send_department_email(dept, subj, body)
                            
                            if "successfully" in result.lower():
                                status.update(label=f"✅ Escalated to {dept.capitalize()} Team!", state="complete", expanded=False)
                                st.session_state.messages.append({
                                    "role": "assistant", 
                                    "content": f"✅ System: Notification sent to {dept.capitalize()} team successfully."
                                })
                            else:
                                status.update(label="❌ Failed to send notification", state="error", expanded=True)
                                st.error(f"Error: {result}")
                                st.session_state.messages.append({
                                    "role": "assistant", 
                                    "content": f"❌ System: Failed to send notification to {dept} team. Error: {result}"
                                })
                            
                            st.rerun()

    # Process new input
    if prompt := st.chat_input("Type your question here..."):
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)
        
        with st.chat_message("assistant"):
            with st.spinner("Analyzing request..."):
                response_text, chunks = intelligent_agent(prompt)
                if "Sources:" in response_text:
                    parts = response_text.split("Sources:")
                    st.markdown(parts[0])
                    with st.expander("📚 View Cited Sources"):
                        st.markdown(parts[1].strip())
                else:
                    st.markdown(response_text)
        
        st.session_state.messages.append({"role": "assistant", "content": response_text, "chunks": chunks})
        st.rerun()

with tab2:
    st.title("📬 Email History")
    @st.fragment(run_every="10s")
    def history_email():
        FILE = os.path.join(os.path.dirname(__file__), "data", "email_history.json")
        if os.path.exists(FILE):
            try:
                with open(FILE, "r") as f:
                    history = json.load(f)
                if not history: st.info("No emails processed yet.")
                else:
                    for entry in history[:8]:
                        with st.expander(f"✉️ {entry['sender']} | {entry['subject']} | {entry['timestamp'][11:16]}"):
                            st.info(entry['incoming'])
                            st.success(entry['response'])
            except: st.error("Error loading email history.")
        else: st.info("No email history found.")
    history_email()

with tab3:
    st.title("📋 Jira History")
    @st.fragment(run_every="10s")
    def history_jira():
        FILE = os.path.join(os.path.dirname(__file__), "data", "jira_history.json")
        if os.path.exists(FILE):
            try:
                with open(FILE, "r") as f:
                    history = json.load(f)
                if not history: st.info("No Jira tickets processed yet.")
                else:
                    for entry in history[:8]:
                        with st.expander(f"🎫 {entry['ticket_id']} | {entry['summary'][:50]} | {entry['timestamp'][11:16]}"):
                            st.markdown(f"**Ticket:** {entry['ticket_id']}")
                            st.markdown(f"**Status:** {entry['status']}")
                            st.info(f"**Found Solution:**\n{entry['solution']}")
            except: st.error("Error loading Jira history.")
        else: st.info("No Jira history found.")
    history_jira()

# Update Sidebar with the LATEST message's chunks if enabled
if show_chunks and st.session_state.messages:
    last_msg = st.session_state.messages[-1]
    if last_msg["role"] == "assistant" and "chunks" in last_msg and last_msg["chunks"]:
        with st.sidebar:
            st.divider()
            st.subheader("🔍 Retrieval Inspector")
            st.caption(f"Found {len(last_msg['chunks'])} relevant chunks")
            
            for i, chunk in enumerate(last_msg["chunks"]):
                meta = chunk.get("metadata", {})
                score = chunk.get("distance", 0)
                ticket_id = meta.get("ticket_id") or meta.get("id") or "NA"
                
                with st.expander(f"📄 Chunk {i+1} | Ticket #{ticket_id} | Score: {score:.2f}"):
                    st.markdown(f"**Subject:** {meta.get('ticket_subject', 'Unknown')}")
                    st.markdown("**Content Snippet:**")
                    st.info(chunk.get("document", "No text"))
                    st.json(meta)
