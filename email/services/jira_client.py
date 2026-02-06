from atlassian import Jira
import os
from config import JIRA_URL, JIRA_EMAIL, JIRA_API_TOKEN

def get_jira_client():
    """Initializes and returns a Jira client."""
    if not JIRA_API_TOKEN:
        return None
        
    return Jira(
        url=JIRA_URL,
        username=JIRA_EMAIL,
        password=JIRA_API_TOKEN,
        cloud=True
    )

def fetch_new_tickets(project_key, last_n_minutes=60):
    """Fetches recently created tickets for a project."""
    jira = get_jira_client()
    if not jira:
        print("Jira credentials not configured.")
        return []

    import sys
    # JQL: created >= -Nm AND project = project_key
    jql = f'project = "{project_key}"'
    print(f"Executing JQL: {jql}")
    sys.stdout.flush()
    try:
        issues = jira.jql(jql)
        print(f"Jira API returned {len(issues.get('issues', []))} issues.")
        sys.stdout.flush()
        return issues.get('issues', [])
    except Exception as e:
        print(f"Error fetching Jira tickets: {e}")
        sys.stdout.flush()
        return []

def post_jira_comment(issue_key, comment_body):
    """Posts a comment to a Jira ticket."""
    jira = get_jira_client()
    if not jira:
        return False
        
    try:
        jira.issue_add_comment(issue_key, comment_body)
        return True
    except Exception as e:
        print(f"Error posting comment to {issue_key}: {e}")
        return False
