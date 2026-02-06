"""Configuration for the ticket agent."""
import os

# Query API (your existing endpoint)
QUERY_API_BASE_URL = os.getenv("QUERY_API_BASE_URL", "http://localhost:8001")
QUERY_API_PATH = "/query"

# Department recipients: mail is sent TO these addresses FROM your Gmail (OAuth account)
DEPARTMENT_EMAILS = {
    "frontend": "manohar.m4475@yahoo.com",
    "backend": "tejasri.vagu@gmail.com",
}

# Whitelist of allowed senders (only process emails from these addresses)
ALLOWED_SENDERS = [
    "nikkihappy007@gmail.com",
    # Add more emails here
]

# Optional: SMTP for sending emails (if not set, emails are logged only)
SMTP_HOST = os.getenv("SMTP_HOST", "")
SMTP_PORT = int(os.getenv("SMTP_PORT", "587"))
SMTP_USER = os.getenv("SMTP_USER", "")
SMTP_PASSWORD = os.getenv("SMTP_PASSWORD", "")
SMTP_FROM_EMAIL = os.getenv("SMTP_FROM_EMAIL", "agent@example.com")

# Gmail API (OAuth2): path to client secret JSON; token.json is created after first auth
GMAIL_CREDENTIALS_JSON = os.getenv("GMAIL_CREDENTIALS_JSON", "credentials.json")
GMAIL_TOKEN_JSON = os.getenv("GMAIL_TOKEN_JSON", "token.json")

# Jira Configuration
JIRA_URL = os.getenv("JIRA_URL", "https://perplexsquad.atlassian.net")
JIRA_EMAIL = os.getenv("JIRA_EMAIL", "tejasri.vagu@gmail.com")
JIRA_API_TOKEN = os.getenv("JIRA_API_TOKEN", "")
JIRA_PROJECT_KEY = os.getenv("JIRA_PROJECT_KEY", "BT") # e.g. "SUP"

# AWS Bedrock configuration for the LangGraph LLM
AWS_REGION = os.getenv("AWS_REGION", "us-east-1")
BEDROCK_MODEL_ID = os.getenv("BEDROCK_MODEL_ID", "us.anthropic.claude-3-5-sonnet-20241022-v2:0")
