import time
import json
import boto3
import os
import sys
from datetime import datetime
from config import (
    AWS_REGION, BEDROCK_MODEL_ID, JIRA_PROJECT_KEY,
    JIRA_URL, JIRA_EMAIL, JIRA_API_TOKEN
)
from services.jira_client import fetch_new_tickets, post_jira_comment
from services.query_client import query_ticket_solution
import re

# Initialize Bedrock
bedrock = boto3.client(service_name="bedrock-runtime", region_name=AWS_REGION)

# Path to history file
HISTORY_FILE = os.path.join(os.path.dirname(__file__), "data", "jira_history.json")

def add_history_entry(issue_key, summary, rag_solution, comment_status):
    """Logs a Jira ticket analysis to the history file."""
    try:
        if not os.path.exists(os.path.dirname(HISTORY_FILE)):
            os.makedirs(os.path.dirname(HISTORY_FILE))
            
        history = []
        if os.path.exists(HISTORY_FILE):
            with open(HISTORY_FILE, "r") as f:
                history = json.load(f)
        
        entry = {
            "timestamp": datetime.now().isoformat(),
            "ticket_id": issue_key,
            "summary": summary,
            "solution": rag_solution,
            "status": comment_status
        }
        
        history.insert(0, entry) # Newest first
        history = history[:100]
        
        with open(HISTORY_FILE, "w") as f:
            json.dump(history, f, indent=2)
    except Exception as e:
        print(f"Error logging jira history: {e}")

def generate_jira_analysis(summary, rag_solution, assignee_name, reporter_name):
    """Generates a professional analysis for a Jira comment using the requested template."""
    prompt = f"""You are a support automation agent.
Provide a professional technical analysis for the following Jira ticket.

Context:
- Ticket Summary: "{summary}"
- Knowledge Base Results: "{rag_solution}"

Rules:
- STRICTLY use the Knowledge Base Results.
- If no solution is found, explicitly state: "no relevant information found".
- Tone: Technical, helpful, professional.
- Do NOT output subject line.
- Do NOT output the header/footer yet, just the CORE solution text.
"""
    body = json.dumps({
        "anthropic_version": "bedrock-2023-05-31",
        "max_tokens": 1000,
        "messages": [{"role": "user", "content": prompt}]
    })
    
    try:
        resp = bedrock.invoke_model(modelId=BEDROCK_MODEL_ID, body=body)
        resp_body = json.loads(resp['body'].read())
        core_response = resp_body['content'][0]['text']
    except Exception as e:
        print(f"Error generating Jira response: {e}")
        core_response = "Error analyzing ticket from knowledge base."

    # Construct the final template
    # Note: Jira uses {color:red} text {color} for wiki markup coloring.
    final_response = (
        f"Hello {assignee_name},\n\n"
        "Based on my knowledge base, here is the information that i have regarding this ticket - \n\n"
        f"{core_response}\n\n"
        f"@{reporter_name}, the team is working on this issue, we appreciate your patience on this topic.\n\n"
        "Regards,\n\n"
        "AI Agent\n\n"
        "*{color:red}this is a AI generated response, agent is still learning and an make mistakes{color}*"
    )
    return final_response

def process_jira_tickets():
    if not JIRA_PROJECT_KEY:
        print("JIRA_PROJECT_KEY not set.")
        sys.stdout.flush()
        return

    print(f"Checking for new Jira tickets in {JIRA_PROJECT_KEY}...")
    sys.stdout.flush()
    
    # Fetch tickets from last 2 hours to be safe
    print("DEBUG: Calling fetch_new_tickets...")
    sys.stdout.flush()
    issues = fetch_new_tickets(JIRA_PROJECT_KEY, last_n_minutes=120)
    print(f"DEBUG: fetch_new_tickets returned {len(issues) if issues else 0} issues.")
    sys.stdout.flush()
    if not issues:
        return

    # Load history to avoid double-processing
    processed_ids = []
    if os.path.exists(HISTORY_FILE):
        with open(HISTORY_FILE, "r") as f:
            history = json.load(f)
            processed_ids = [h['ticket_id'] for h in history]

    for issue in issues:
        issue_key = issue['key']
        if issue_key in processed_ids:
            continue
            
        summary = issue['fields']['summary']
        description = issue['fields'].get('description') or ""
        full_text = f"{summary}\n{description}"
        
        print(f"\nAnalyzing Jira ticket: {issue_key} - {summary}")
        sys.stdout.flush()
        
        # 1. RAG Query
        rag_raw = query_ticket_solution(summary)
        try:
            rag_json = json.loads(rag_raw)
            rag_solution = rag_json.get('answer', rag_raw)
        except:
            rag_solution = rag_raw
            
        # 2. Get Assignee and Reporter names
        fields = issue['fields']
        assignee = fields.get('assignee')
        assignee_name = assignee.get('displayName', 'Team') if assignee else 'Team'
        
        reporter = fields.get('reporter')
        reporter_name = reporter.get('displayName', 'there') if reporter else 'there'
        
        # 3. Generate Comment
        analysis = generate_jira_analysis(summary, rag_solution, assignee_name, reporter_name)
        
        # 3. Post Comment
        print(f"Posting automated comment to {issue_key}...")
        sys.stdout.flush()
        success = post_jira_comment(issue_key, analysis)
        
        # 4. Log History
        add_history_entry(issue_key, summary, rag_solution, "Posted" if success else "Failed")
        print("Done.")
        sys.stdout.flush()

if __name__ == "__main__":
    print(f"Jira Processor started. Monitoring project: {JIRA_PROJECT_KEY}")
    sys.stdout.flush()
    while True:
        try:
            process_jira_tickets()
        except Exception as e:
            print(f"Error in Jira loop: {e}")
            sys.stdout.flush()
        
        time.sleep(60) # Poll Jira every minute
