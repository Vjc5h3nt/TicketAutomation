import time
import json
import boto3
import os
import sys
from datetime import datetime
from config import AWS_REGION, BEDROCK_MODEL_ID, DEPARTMENT_EMAILS, ALLOWED_SENDERS
from services.gmail_read import list_unread_emails, get_email_content, mark_email_as_read
from services.gmail_send import send_email_via_gmail
from services.query_client import query_ticket_solution
import re

# Initialize Bedrock
bedrock = boto3.client(service_name="bedrock-runtime", region_name=AWS_REGION)

# Path to history file
HISTORY_FILE = os.path.join(os.path.dirname(__file__), "data", "email_history.json")

def add_history_entry(sender, subject, incoming_body, sent_to, response_body):
    """Logs an email transaction to the history file."""
    try:
        if not os.path.exists(os.path.dirname(HISTORY_FILE)):
            os.makedirs(os.path.dirname(HISTORY_FILE))
            
        history = []
        if os.path.exists(HISTORY_FILE):
            with open(HISTORY_FILE, "r") as f:
                history = json.load(f)
        
        entry = {
            "timestamp": datetime.now().isoformat(),
            "sender": sender,
            "subject": subject,
            "incoming": incoming_body,
            "sent_to": sent_to,
            "response": response_body
        }
        
        history.insert(0, entry) # Newest first
        # Keep only last 100 entries
        history = history[:100]
        
        with open(HISTORY_FILE, "w") as f:
            json.dump(history, f, indent=2)
    except Exception as e:
        print(f"Error logging history: {e}")

def analyze_intent(email_body):
    """
    Step 1: Understand User Intent
    Returns JSON: { "is_escalation": bool, "summary": str }
    """
    print(f"Analyzing intent for email body (len: {len(email_body)})...")
    sys.stdout.flush()
    prompt = f"""You are a support email triage agent. Analyze the following email body to determine:
1. The core issue description (summary).
2. If the user is explicitly asking to ESCALATE or SHARE with a specific team (e.g. "please forward to dev team", "escalate this", "alert the team").
   - Mere mentions of "urgent" or "help" do NOT count as escalation. Current intent must be explicitly to involve others.

Email Body:
{email_body}

Output JSON ONLY:
{{
  "summary": "Core issue description",
  "is_escalation": true/false
}}
"""
    body = json.dumps({
        "anthropic_version": "bedrock-2023-05-31",
        "max_tokens": 300,
        "messages": [{"role": "user", "content": prompt}]
    })

    try:
        resp = bedrock.invoke_model(modelId=BEDROCK_MODEL_ID, body=body)
        resp_body = json.loads(resp['body'].read())
        content = resp_body['content'][0]['text']
        # Extract JSON
        json_match = re.search(r'\{.*\}', content, re.DOTALL)
        if json_match:
            return json.loads(json_match.group())
        return {"summary": email_body, "is_escalation": False}
    except Exception as e:
        print(f"Error analyzing intent: {e}")
        return {"summary": email_body, "is_escalation": False}

def generate_email_response(user_email_body, retrieved_knowledge, ticket_sender, receiver_team):
    """
    Generates the strict professional email response based on user template.
    """
    # Extract first name from sender if it's an email
    sender_first_name = ticket_sender.split('@')[0] if '@' in ticket_sender else ticket_sender
    if '<' in sender_first_name:
        sender_first_name = sender_first_name.split('<')[-1].split('>')[0]
    
    # Simple name cleanup (e.g. from "firstname.lastname" or "First Last")
    sender_first_name = sender_first_name.split('.')[0].split(' ')[0].capitalize()

    system_prompt = """You are an email support RAG agent.
Your task is to generate accurate, factual, and concise email responses based only on the provided inputs and retrieved knowledge.

Rules (MANDATORY)
1. Do NOT hallucinate or assume any information.
2. Do NOT add creative language, empathy phrases, or extra explanations.
3. Use only: User email content, Extracted user name, Retrieved vector database knowledge.
4. If no relevant knowledge is found, clearly state that no resolution is available.
5. Follow the exact email format given below.
6. Do not change sentence structure unless variables are substituted.
7. Do not add greetings, closings, or signatures beyond the template.
8. Output only the final email content. No markdown. No explanations. No metadata.
"""

    prompt = f"""Input Variables:
{{receiver_team}} → {receiver_team}
{{ticket_sender_first_name}} → {sender_first_name}
{{ticket_sender}} → {ticket_sender}
{{user_email_body}} → {user_email_body}
{{retrieved_knowledge}} → {retrieved_knowledge}

Response Template (STRICTLY FOLLOW):
Hello {{receiver_team}},

The user {{ticket_sender_first_name}} has raised an issue. The issue description is:
{{user_email_body}}

Based on my initial knowledge, here is the resolution details:
{{retrieved_knowledge}}

@{{ticket_sender}}, our team is working on this issue. We will update you shortly.

Failure Handling:
If {{retrieved_knowledge}} is empty or not relevant, replace that section with:
Based on my initial knowledge, no relevant resolution details are available at this time.
"""

    body = json.dumps({
        "anthropic_version": "bedrock-2023-05-31",
        "system": system_prompt,
        "max_tokens": 1000,
        "messages": [{"role": "user", "content": prompt}]
    })
    
    try:
        resp = bedrock.invoke_model(modelId=BEDROCK_MODEL_ID, body=body)
        resp_body = json.loads(resp['body'].read())
        return resp_body['content'][0]['text']
    except Exception as e:
        print(f"Error generating email: {e}")
        return f"Hello {receiver_team},\n\nThe user {sender_first_name} has raised an issue.\n\nBased on my initial knowledge, no relevant resolution details are available at this time.\n\n@{ticket_sender}, our team is working on this issue."


def classify_department(ticket_text, solution_text):
    """Use Bedrock to deduce department (frontend/backend)"""
    prompt = f"""You are a ticket routing assistant.
Based on the following ticket and its solution, decide if this issue should be sent to the 'frontend' or 'backend' team.
Reply with ONLY the word 'frontend' or 'backend'.

Ticket: {ticket_text}
Solution: {solution_text}

Department:"""
    
    body = json.dumps({
        "anthropic_version": "bedrock-2023-05-31",
        "max_tokens": 10,
        "temperature": 0,
        "messages": [{"role": "user", "content": prompt}]
    })
    
    try:
        response = bedrock.invoke_model(modelId=BEDROCK_MODEL_ID, body=body)
        response_body = json.loads(response["body"].read())
        dept = response_body["content"][0]["text"].strip().lower()
        if "frontend" in dept: return "frontend"
        if "backend" in dept: return "backend"
        return "backend" # Default
    except Exception as e:
        print(f"Classification error: {e}")
        return "backend"

def process_emails():
    print("Checking for new emails...")
    sys.stdout.flush()
    messages = list_unread_emails()
    if not messages:
        # print("No new emails.")
        sys.stdout.flush()
        return

    for msg_meta in messages:
        msg_id = msg_meta['id']
        email_data = get_email_content(msg_id)
        if not email_data:
            continue
            
        # 0. SENDER WHITELIST CHECK
        sender_email = email_data['sender']
        email_match = re.search(r'<(.+?)>', sender_email)
        clean_sender_email = email_match.group(1) if email_match else sender_email
        
        if clean_sender_email not in ALLOWED_SENDERS:
            print(f"Skipping email from unauthorized sender: {clean_sender_email}")
            sys.stdout.flush()
            continue
            
        print(f"\nProcessing email from {clean_sender_email}: {email_data['subject']}")
        sys.stdout.flush()
        
        # 1. Analyze Intent
        intent = analyze_intent(email_data['body'])
        print(f"Intent detected: Escalation={intent['is_escalation']}")
        sys.stdout.flush()
        
        # 2. Retrieve Knowledge via RAG
        rag_raw = query_ticket_solution(intent['summary'])
        try:
            rag_json = json.loads(rag_raw)
            if isinstance(rag_json, dict) and 'answer' in rag_json:
                rag_solution = rag_json['answer']
                if rag_json.get('citations'):
                    rag_solution += "\n\nReference: " + str(rag_json['citations'])
            else:
                rag_solution = rag_raw
        except:
            rag_solution = rag_raw
            
        # 3. Handle Escalation and Response Generation
        sent_to = ""
        if intent['is_escalation']:
            # Escalation: Deduce department and send to Team, CC User
            dept = classify_department(intent['summary'], rag_solution)
            receiver_team = f"{dept.capitalize()} Team"
            to_addr = DEPARTMENT_EMAILS.get(dept, DEPARTMENT_EMAILS['backend'])
            sent_to = to_addr
            
            # Generate Response with receiver_team
            response_body = generate_email_response(email_data['body'], rag_solution, email_data['sender'], receiver_team)
            
            full_to = f"{to_addr}, {clean_sender_email}"
            subject = f"ESCALATION ({dept.upper()}): {email_data['subject']}"
            print(f"Sending Escalation email to {full_to} (Dept: {dept})")
            sys.stdout.flush()
            send_email_via_gmail(to=full_to, subject=subject, body=response_body)
        else:
            # Direct Reply: TO User
            sent_to = clean_sender_email
            receiver_team = "User" # Or some other default
            
            # Generate Response
            response_body = generate_email_response(email_data['body'], rag_solution, email_data['sender'], receiver_team)
            
            subject = f"Re: {email_data['subject']}"
            print(f"Sending Direct Reply to {clean_sender_email}")
            sys.stdout.flush()
            send_email_via_gmail(to=clean_sender_email, subject=subject, body=response_body)
            
        # 5. Log History
        add_history_entry(
            sender=clean_sender_email,
            subject=email_data['subject'],
            incoming_body=email_data['body'],
            sent_to=sent_to,
            response_body=response_body
        )
            
        # 6. Mark processed
        mark_email_as_read(msg_id)
        print("Done.")
        sys.stdout.flush()

if __name__ == "__main__":
    print("Email Processor started. Monitoring inbox...")
    sys.stdout.flush()
    while True:
        try:
            process_emails()
        except Exception as e:
            print(f"Error in loop: {e}")
            sys.stdout.flush()
        
        # print("Waiting 15 seconds...")
        # sys.stdout.flush()
        time.sleep(15)
