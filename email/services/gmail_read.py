import base64
from concurrent.futures import ThreadPoolExecutor
from services.gmail_send import get_gmail_service

def list_unread_emails():
    """List unread messages (query: 'is:unread'). Returns list of message objects."""
    service = get_gmail_service()
    if not service:
        return []
    
    try:
        results = service.users().messages().list(userId='me', q='is:unread newer_than:1h').execute()
        return results.get('messages', [])
    except Exception as e:
        print(f"Error listing emails: {e}")
        return []

def get_email_content(message_id):
    """Fetch full email content by ID. Returns dict with sender, subject, body."""
    service = get_gmail_service()
    try:
        msg = service.users().messages().get(userId='me', id=message_id, format='full').execute()
        
        headers = msg['payload']['headers']
        subject = next((h['value'] for h in headers if h['name'] == 'Subject'), "No Subject")
        sender = next((h['value'] for h in headers if h['name'] == 'From'), "Unknown")
        
        # Extract Body (snippet or full text)
        snippet = msg.get('snippet', '')
        body = snippet # Fallback
        
        # Try to find plain text part
        parts = msg['payload'].get('parts', [])
        for part in parts:
            if part['mimeType'] == 'text/plain':
                data = part['body'].get('data')
                if data:
                    body = base64.urlsafe_b64decode(data).decode()
                    break
        
        return {
            "id": message_id,
            "sender": sender,
            "subject": subject,
            "body": body,
            "snippet": snippet
        }
    except Exception as e:
        print(f"Error reading email {message_id}: {e}")
        return None

def mark_email_as_read(message_id):
    """Remove 'UNREAD' label from email."""
    service = get_gmail_service()
    try:
        service.users().messages().modify(
            userId='me', 
            id=message_id, 
            body={'removeLabelIds': ['UNREAD']}
        ).execute()
        print(f"Marked email {message_id} as read.")
    except Exception as e:
        print(f"Error marking email as read: {e}")
